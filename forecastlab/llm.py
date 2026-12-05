"""OpenRouter client for the backtest: gpt-oss-120b pinned to Groq.

- provider.only = ["groq"], allow_fallbacks = false, require_parameters = true
- reasoning.effort = "low"; no ":online" suffix, no plugins, no tools
- every call goes through the budget Ledger; replies are cached on disk by
  request hash (plus a replicate tag), so reruns never pay twice
- the serving provider reported by OpenRouter must be Groq, or the reply is rejected
"""

import hashlib
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import config
from .budget import Ledger

API = "https://openrouter.ai/api/v1"
MODEL = "openai/gpt-oss-120b"
PRICE_IN = 0.15 / 1e6       # USD per input token (Groq via OpenRouter)
PRICE_OUT = 0.60 / 1e6      # USD per output token, reasoning included
MAX_TOKENS = 3000


class LLMError(RuntimeError):
    pass


def request_body(messages: list[dict], schema: dict | None, max_tokens: int = MAX_TOKENS) -> dict:
    body = {
        "model": MODEL,
        "messages": messages,
        "provider": {"only": ["groq"], "allow_fallbacks": False, "require_parameters": True},
        "reasoning": {"effort": "low"},
        "max_tokens": max_tokens,
        "usage": {"include": True},
    }
    if schema is not None:
        body["response_format"] = {"type": "json_schema",
                                   "json_schema": {"name": "reply", "strict": True, "schema": schema}}
    return body


def worst_case_cost(body: dict) -> float:
    est_in = len(json.dumps(body["messages"])) / 3          # conservative: ~3 chars per token
    return est_in * PRICE_IN + body["max_tokens"] * PRICE_OUT


class OpenRouter:
    def __init__(self, ledger: Ledger, cache_dir: Path, api_key: str | None = None):
        self.key = api_key or config.env("OPENROUTER_API_KEY")
        if not self.key:
            raise SystemExit("OPENROUTER_API_KEY missing from .env")
        self.ledger, self.cache_dir = ledger, Path(cache_dir)

    def _post(self, path: str, body: dict | None = None, method: str = "POST") -> dict:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(API + path, data=data, method=method, headers={
            "Authorization": f"Bearer {self.key}", "Content-Type": "application/json",
            "X-Title": "forecast-lab (non-commercial research)"})
        with urllib.request.urlopen(req, timeout=180) as r:
            return json.loads(r.read().decode())

    def credits(self) -> dict:
        return self._post("/credits", method="GET")["data"]

    def cache_key(self, body: dict, replicate: str = "") -> str:
        return hashlib.sha256((json.dumps(body, sort_keys=True) + "|" + replicate).encode()).hexdigest()

    def chat(self, body: dict, replicate: str = "", meta: dict | None = None) -> dict:
        """Returns {"content", "usage", "cost_usd", "provider", "cached"}."""
        key = self.cache_key(body, replicate)
        cp = self.cache_dir / key[:2] / f"{key}.json"
        if cp.exists():
            return {**json.loads(cp.read_text()), "cached": True}
        last_err = None
        for attempt in range(3):
            res = self.ledger.reserve(worst_case_cost(body))
            try:
                resp = self._post("/chat/completions", body)
            except urllib.error.HTTPError as e:
                self.ledger.release(res)
                detail = e.read().decode(errors="replace")[:300]
                last_err = f"HTTP {e.code}: {detail}"
                if e.code == 429 or e.code >= 500:
                    time.sleep(20 * (attempt + 1))
                    continue
                raise LLMError(last_err) from e
            except Exception as e:                      # network error: nothing billed
                self.ledger.release(res)
                last_err = repr(e)
                time.sleep(20 * (attempt + 1))
                continue
            usage = resp.get("usage") or {}
            cost = usage.get("cost")
            if cost is None:
                cost = usage.get("prompt_tokens", 0) * PRICE_IN + usage.get("completion_tokens", 0) * PRICE_OUT
            provider = resp.get("provider", "")
            self.ledger.settle(res, float(cost), {**(meta or {}), "provider": provider,
                                                  "prompt_tokens": usage.get("prompt_tokens"),
                                                  "completion_tokens": usage.get("completion_tokens")})
            if "error" in resp:
                raise LLMError(f"provider error: {str(resp['error'])[:300]}")
            if provider.lower() != "groq":
                raise LLMError(f"served by {provider!r}, not Groq; reply rejected")
            choice = (resp.get("choices") or [{}])[0]
            out = {"content": (choice.get("message") or {}).get("content") or "",
                   "finish_reason": choice.get("finish_reason"),
                   "usage": usage, "cost_usd": float(cost), "provider": provider, "id": resp.get("id")}
            cp.parent.mkdir(parents=True, exist_ok=True)
            cp.write_text(json.dumps(out))
            return {**out, "cached": False}
        raise LLMError(f"gave up after 3 attempts: {last_err}")
