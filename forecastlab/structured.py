"""Point-in-time structured evidence: numeric series as known at t.

Which series a market gets is decided by fixed regexes on the QUESTION TEXT
(not the Manifold tag: most Bitcoin markets are tagged "economics").

Every item has the same shape:
    {"id", "source", "series", "label", "unit", "url",
     "values": [{"date": "YYYY-MM-DD", "value": float, "observed_ms": int}, ...],
     "vintage_ms": int | None}      # ALFRED: the vintage (realtime) date used

Leakage rules (tests in tests/test_structured.py):
- observed_ms is the moment the value became final (a daily close: the END of
  the UTC day; an observation: the end of its period). Every value must have
  observed_ms < t.
- ALFRED values are taken from the vintage in force on the day BEFORE t's
  UTC date (realtime_start = realtime_end = date(t) - 1 day), so a release
  published on t's own date can never be used. vintage_ms < t is checked too.
"""

import hashlib
import re
from datetime import datetime, timedelta, timezone

DAY_MS = 86_400_000
LOOKBACK_DAYS = 30          # daily series: last 30 completed days before t


def utc_date(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d")


def date_ms(d: str) -> int:
    return int(datetime.strptime(d, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000)


def day_end_ms(d: str) -> int:
    """A daily close for UTC date d is final at the start of the next UTC day."""
    return date_ms(d) + DAY_MS


def item_id(source: str, series: str, t_ms: int) -> str:
    return "S" + hashlib.sha256(f"{source}|{series}|{t_ms}".encode()).hexdigest()[:10]


def filter_before(item: dict, t_ms: int) -> dict:
    """The leakage gate: drop any value not final strictly before t."""
    vals = [v for v in item["values"] if v["observed_ms"] < t_ms]
    return {**item, "values": vals}


def vintage_date_for(t_ms: int) -> str:
    """ALFRED vintage used for a forecast at t: the calendar day before t's UTC date."""
    return utc_date(t_ms - DAY_MS)


# ------------------------------------------------------------ routing

def match_series(question: str, routes: list[tuple[str, dict]]) -> list[dict]:
    """routes: [(regex, spec)], first match per spec key wins; returns matched specs in order."""
    q = question.lower()
    out, seen = [], set()
    for pattern, spec in routes:
        key = (spec["source"], spec["series"])
        if key not in seen and re.search(pattern, q):
            seen.add(key)
            out.append(spec)
    return out


# ------------------------------------------------------------ sources in use
#
# Only sources whose terms allow this use are wired in (docs/terms.md §9):
#   NOAA (public domain): HURDAT2 climatology, SPC tornado reports.
# Not wired in, pending written permission: ALFRED/FRED (terms ban AI-related use
# and storage), crypto/index price APIs (no source's terms clearly allow it).

ROUTES = [
    (r"\bhurricane", {"source": "noaa", "series": "hurdat2"}),
    (r"\btornado", {"source": "noaa", "series": "spc-tornado"}),
]


def fetch(question: str, t_ms: int, clients: dict) -> dict:
    """clients: {"hurdat2": Client, "spc": Client}. Returns {"items", "attempts"}."""
    from . import noaa
    from .http import FetchError, RateLimited
    items, attempts = [], []
    for spec in match_series(question, ROUTES):
        try:
            if spec["series"] == "hurdat2":
                it = noaa.hurricane_climatology(clients["hurdat2"], t_ms)
            else:
                it = noaa.tornado_reports(clients["spc"], t_ms)
        except RateLimited:
            raise
        except FetchError as e:
            attempts.append({**spec, "error": str(e)[:200]})
            continue
        kept = filter_before(it, t_ms)
        if kept.get("vintage_ms") is not None and not kept["vintage_ms"] < t_ms:
            attempts.append({**spec, "dropped": "vintage not before t"})
            continue
        attempts.append({**spec, "values": len(it["values"]),
                         "dropped_at_or_after_t": len(it["values"]) - len(kept["values"])})
        if kept["values"]:
            items.append(kept)
    return {"items": items, "attempts": attempts}
