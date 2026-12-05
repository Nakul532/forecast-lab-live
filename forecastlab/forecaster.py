"""Prompt building and reply parsing for the forecaster (docs/protocol.md §7.3).

The prompt is rendered only from a leakage-checked model input (leakage.py).
Market-blind prompts drop market_prob_at_t entirely.
"""

import json

from . import leakage

SYSTEM = """You are a careful, calibrated forecaster working on prediction-market questions.
You are given a question, possibly some evidence, and sometimes a market price. Estimate the probability that the question resolves YES.

Rules:
- Use only the information provided and your general background knowledge. Do not assume you know anything that happened after the forecast date.
- Evidence items have IDs in square brackets. Cite the IDs you actually relied on in cited_ids (an empty list is fine).
- Questions with a deadline often resolve NO when nothing has happened yet; think about base rates and how much time remains.
- Abstain (abstain = true) when you lack relevant evidence. In particular, abstain when:
  * the question asks whether a price, index level, exchange rate or other market quantity will cross a threshold, and no recent value of that quantity is given in the input; or
  * the only background is Wikipedia articles marked "matched by search" (these were found by keyword search and are often off-topic) and there is no structured data or news; or
  * nothing provided bears on the question and you would only be guessing from a generic base rate.
  Do not abstain merely because the question is hard if the evidence is relevant. Always still give your best probability.
- probability must be between 0.01 and 0.99. Keep rationale under 80 words.
Reply with JSON only."""

SCHEMA = {
    "type": "object",
    "properties": {
        "probability": {"type": "number"},
        "abstain": {"type": "boolean"},
        "rationale": {"type": "string"},
        "cited_ids": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["probability", "abstain", "rationale", "cited_ids"],
    "additionalProperties": False,
}

PROMPT_VERSION = "v2"   # v2: abstain rules (protocol §7.7) and Wikipedia match type shown
ARMS = ("A", "A2", "B", "C")    # A = stated date t; A2 = repeat of A; B = stated run date; C = no stated date


class ParseError(ValueError):
    pass


def date_line(when_iso: str) -> str:
    when = when_iso.replace("T", " ").replace("Z", " UTC")
    return f"Forecast date: {when}. Treat this as today. You know nothing about events after it."


def render(rec: dict, market_aware: bool, arm: str = "A", run_date_iso: str | None = None) -> str:
    leakage.check_model_input(rec, _t_ms(rec))
    lines = []
    if arm in ("A", "A2"):
        lines.append(date_line(rec["forecast_time"]))
    elif arm == "B":
        lines.append(date_line(run_date_iso))
    elif arm != "C":
        raise ValueError(arm)
    lines += ["", f"Question: {rec['question']}"]
    if market_aware:
        lines.append(f"MARKET: on Manifold (a play-money prediction market) the probability at the forecast "
                     f"time was {rec['market_prob_at_t'] * 100:.1f}%.")
    if rec["data"]:
        lines += ["", "Structured data (all values final before the forecast date):"]
        for d in rec["data"]:
            vals = "; ".join(f"{v['date']}: {json.dumps(v['value'], separators=(',', ':'))}" for v in d["values"])
            lines.append(f"[{d['id']}] {d['source']}. {d['label']} ({d['unit']}). {vals}")
    if rec["background"]:
        lines += ["", "Background (Wikipedia, as saved before the forecast date):"]
        for b in rec["background"]:
            how = "matched by title" if b.get("match") == "title" else "matched by search"
            lines.append(f"[{b['id']}] {b['title']} (revision of {b['revision_time'][:10]}; {how}): {b['text']}")
    if rec["evidence"]:
        lines += ["", "News headlines (GDELT, first seen before the forecast date, newest first):"]
        for e in rec["evidence"]:
            lines.append(f"[{e['id']}] {e['seen'][:10]} {e['domain']}: {e['title']}")
    if not (rec["data"] or rec["background"] or rec["evidence"]):
        lines += ["", "No evidence is available for this question."]
    return "\n".join(lines)


def _t_ms(rec: dict) -> int:
    from datetime import datetime, timezone
    return int(datetime.strptime(rec["forecast_time"], "%Y-%m-%dT%H:%M:%SZ")
               .replace(tzinfo=timezone.utc).timestamp() * 1000)


def messages(user: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def evidence_ids(rec: dict) -> set[str]:
    return {x["id"] for k in ("data", "background", "evidence") for x in rec[k]}


def parse(content: str, valid_ids: set[str]) -> dict:
    try:
        obj = json.loads(content)
    except (json.JSONDecodeError, TypeError) as e:
        raise ParseError(f"not JSON: {str(content)[:120]!r}") from e
    if not isinstance(obj, dict) or set(SCHEMA["required"]) - set(obj):
        raise ParseError(f"missing fields: {obj!r}"[:200])
    p = obj["probability"]
    if not isinstance(p, (int, float)) or not 0 <= p <= 1:
        raise ParseError(f"bad probability {p!r}")
    cited = [c for c in obj["cited_ids"] if isinstance(c, str)]
    return {"probability": min(max(float(p), 0.01), 0.99), "raw_probability": float(p),
            "abstain": bool(obj["abstain"]), "rationale": str(obj["rationale"])[:1000],
            "cited_ids": cited, "invalid_cited_ids": [c for c in cited if c not in valid_ids]}
