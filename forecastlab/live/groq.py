"""Groq client for live forecasts (free key). Same model as the backtest.

- Hard daily cap on calls (DAILY_CAP), enforced before every call.
- Paced to stay under the free tier's 8,000 tokens-per-minute limit (one call
  uses about 1,700-2,500 tokens, so MIN_INTERVAL_S = 20 s between calls).
- A per-minute limit (HTTP 429 mentioning "per minute") waits 60 s and retries
  once. Any other 429 (daily quota) stops the day: GroqRefused is raised, never
  retried in a loop. One retry on a 5xx or network error.
- Error text is reduced to the kind of limit before it is recorded: the raw
  reply names the Groq organization, which must not be published.
"""

import json
import time
import urllib.error
import urllib.request

from .. import config

API = "https://api.groq.com/openai/v1/chat/completions"
MODEL = "openai/gpt-oss-120b"
DAILY_CAP = 60
MIN_INTERVAL_S = 20.0
PER_MINUTE_WAIT_S = 60.0
MAX_TOKENS = 3000


class DailyCapReached(RuntimeError):
    pass


class GroqRefused(RuntimeError):
    pass


def limit_kind(detail: str) -> str:
    d = detail.lower()
    for key, name in (("tokens per minute", "tokens per minute"), ("requests per minute", "requests per minute"),
                      ("tokens per day", "tokens per day"), ("requests per day", "requests per day")):
        if key in d or f"({''.join(w[0] for w in key.split())})" in d:
            return name
    return "unspecified limit"


class GroqError(RuntimeError):
    """A single failed call (e.g. the provider could not produce valid JSON)."""


def request_body(messages: list[dict], schema: dict) -> dict:
    return {
        "model": MODEL, "messages": messages, "reasoning_effort": "low",
        "max_completion_tokens": MAX_TOKENS,
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "reply", "strict": True, "schema": schema}},
    }


def _scrub(detail: str) -> str:
    import re
    return re.sub(r"org_[A-Za-z0-9]+", "org_[redacted]", detail)[:200]


class Groq:
    def __init__(self, api_key: str | None = None, cap: int = DAILY_CAP, post=None, sleep=time.sleep):
        self.key = api_key or config.env("GROQ_API_KEY")
        if not self.key and post is None:
            raise SystemExit("GROQ_API_KEY missing (.env locally, a repository secret in Actions)")
        self.cap, self.calls, self._last = cap, 0, 0.0
        self._post = post or self._http_post
        self._sleep = sleep

    def _http_post(self, body: dict) -> dict:
        req = urllib.request.Request(API, data=json.dumps(body).encode(), method="POST", headers={
            "Authorization": f"Bearer {self.key}", "Content-Type": "application/json",
            "User-Agent": config.USER_AGENT})
        with urllib.request.urlopen(req, timeout=180) as r:
            return json.loads(r.read().decode())

    def chat(self, messages: list[dict], schema: dict) -> str:
        if self.calls >= self.cap:
            raise DailyCapReached(f"daily cap of {self.cap} calls reached")
        body = request_body(messages, schema)
        for attempt in range(2):
            wait = MIN_INTERVAL_S - (time.monotonic() - self._last)
            if wait > 0:
                self._sleep(wait)
            self._last = time.monotonic()
            self.calls += 1
            try:
                resp = self._post(body)
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:300]
                if e.code == 429:
                    kind = limit_kind(detail)
                    if kind.endswith("per minute") and attempt == 0 and self.calls < self.cap:
                        self._sleep(PER_MINUTE_WAIT_S)
                        continue
                    raise GroqRefused(f"HTTP 429: Groq {kind} reached") from e
                if e.code >= 500 and attempt == 0 and self.calls < self.cap:
                    self._sleep(30)
                    continue
                raise GroqError(f"HTTP {e.code}: {_scrub(detail)}") from e
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if attempt == 0 and self.calls < self.cap:
                    self._sleep(30)
                    continue
                raise GroqError(repr(e)) from e
            choice = (resp.get("choices") or [{}])[0]
            return (choice.get("message") or {}).get("content") or ""
        raise GroqError("no reply")
