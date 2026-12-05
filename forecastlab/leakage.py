"""Leakage guards. The model only ever sees records built by build_model_input,
and every record is checked by check_model_input before it is written.

Allowlist, not blocklist: any field not listed here never reaches the model.
"""

from datetime import datetime, timezone

from . import config

MODEL_INPUT_FIELDS = {"market_id", "question", "forecast_time", "market_prob_at_t", "evidence", "background", "data"}
EVIDENCE_FIELDS = {"id", "title", "domain", "seen"}
BACKGROUND_FIELDS = {"id", "title", "revision_time", "match", "text"}   # Wikipedia, revision before t
DATA_FIELDS = {"id", "source", "label", "unit", "vintage", "values"}   # structured series
DATA_VALUE_FIELDS = {"date", "value", "observed"}

# Fields that reveal or hint at the outcome or post-t activity. Listed so tests
# can assert none of them ever appear, even nested.
FORBIDDEN_FIELDS = {
    "resolution", "resolutionTime", "resolutionProbability", "isResolved", "resolverId",
    "closeTime", "probability", "p", "pool", "volume", "volume24Hours",
    "uniqueBettorCount", "lastBetTime", "lastUpdatedTime", "lastCommentTime",
    "description", "textDescription", "outcome",
}


class LeakageError(AssertionError):
    pass


def iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_model_input(market: dict, t_ms: int, market_prob: float, evidence: list[dict],
                      background: list[dict] | None = None, data: list[dict] | None = None) -> dict:
    rec = {
        "market_id": market["id"],
        "question": market["question"],
        "forecast_time": iso(t_ms),
        "market_prob_at_t": round(market_prob, 4),
        "evidence": [{"id": e["id"], "title": e["title"], "domain": e["domain"], "seen": iso(e["seen_ms"])}
                     for e in evidence if e["seen_ms"] < t_ms],
        "background": [{"id": b["id"], "title": b["title"], "revision_time": iso(b["revision_ms"]),
                        "match": "title" if str(b.get("found_by", "")).startswith("title") else "search",
                        "text": b["text"]}
                       for b in (background or []) if b["revision_ms"] < t_ms],
        "data": [_data_item(d, t_ms) for d in (data or [])
                 if d.get("vintage_ms") is None or d["vintage_ms"] < t_ms],
    }
    check_model_input(rec, t_ms)
    return rec


def _data_item(d: dict, t_ms: int) -> dict:
    out = {"id": d["id"], "source": d["source"], "label": d["label"], "unit": d["unit"],
           "values": [{"date": v["date"], "value": v["value"], "observed": iso(v["observed_ms"])}
                      for v in d["values"] if v["observed_ms"] < t_ms]}
    if d.get("vintage_ms") is not None:
        out["vintage"] = iso(d["vintage_ms"])
    return out


def _walk_keys(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from _walk_keys(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk_keys(v)


def check_model_input(rec: dict, t_ms: int) -> None:
    extra = set(rec) - MODEL_INPUT_FIELDS
    if extra:
        raise LeakageError(f"unexpected fields in model input: {sorted(extra)}")
    bad = set(_walk_keys(rec)) & FORBIDDEN_FIELDS
    if bad:
        raise LeakageError(f"forbidden fields in model input: {sorted(bad)}")
    if rec["forecast_time"] != iso(t_ms):
        raise LeakageError("forecast_time does not match t")
    for e in rec["evidence"]:
        if set(e) - EVIDENCE_FIELDS:
            raise LeakageError(f"unexpected evidence fields: {sorted(set(e) - EVIDENCE_FIELDS)}")
        if not e["seen"] < rec["forecast_time"]:   # ISO-8601 UTC strings sort chronologically
            raise LeakageError(f"evidence {e['id']} seen at {e['seen']}, not before t {rec['forecast_time']}")
    for b in rec.get("background", []):
        if set(b) - BACKGROUND_FIELDS:
            raise LeakageError(f"unexpected background fields: {sorted(set(b) - BACKGROUND_FIELDS)}")
        if not b["revision_time"] < rec["forecast_time"]:
            raise LeakageError(f"Wikipedia revision {b['id']} saved at {b['revision_time']}, "
                               f"not before t {rec['forecast_time']}")
    _check_data(rec)


def _check_data(rec: dict) -> None:
    for d in rec.get("data", []):
        if set(d) - DATA_FIELDS:
            raise LeakageError(f"unexpected data fields: {sorted(set(d) - DATA_FIELDS)}")
        if "vintage" in d and not d["vintage"] < rec["forecast_time"]:
            raise LeakageError(f"data {d['id']} vintage {d['vintage']} not before t {rec['forecast_time']}")
        for v in d["values"]:
            if set(v) - DATA_VALUE_FIELDS:
                raise LeakageError(f"unexpected data value fields: {sorted(set(v) - DATA_VALUE_FIELDS)}")
            if not v["observed"] < rec["forecast_time"]:
                raise LeakageError(f"data {d['id']} value for {v['date']} observed {v['observed']}, "
                                   f"not before t {rec['forecast_time']}")


def check_market_window(market: dict) -> None:
    if (market.get("resolutionTime") or 0) <= config.MODEL_RELEASE_MS:
        raise LeakageError(f"market {market['id']} resolved before the window start")


def check_snapshot(last_bet_ms: int | None, t_ms: int) -> None:
    if last_bet_ms is None or not last_bet_ms < t_ms:
        raise LeakageError(f"price snapshot uses a bet at {last_bet_ms}, not before t {t_ms}")
