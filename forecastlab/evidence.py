"""Point-in-time evidence from GDELT DOC 2.0: titles, URLs, domains, seen dates.

Rules (docs/protocol.md §4):
- Query window is [t - 30 days, t - 24 h] (GDELT overflows its end date by up to
  ~20 h); every returned item is re-checked
  and dropped unless its seendate is strictly before t.
- Titles only. Article bodies are never fetched, because pages edited after t
  could leak later information.
- seendate is usually when GDELT first saw the article (not publication), which
  is at or after publication, so "seendate < t" errs on the safe side.
"""

import hashlib
import re
from datetime import datetime, timedelta, timezone

from . import config
from .http import Client, FetchError, RateLimited

_STOP = set("""
a an and are as at be before by can do does end for from has have how if in into is it its
of on or than that the their this to was were what when where which who will with would
any after again all also between during each more most new over same some such under until
up very yes no not get got make made reach reaches reached least less next first last per
below above higher lower greater fewer exceed exceeds exceeded exceeding hit hits close closes
rise rises fall falls drop drops remain remains stay stays still ever yet about around within
through without there these those been being should could might must much many other another
one two three four five ten hundred thousand million billion percent happen happens happened
occur occurs day days week weeks month months year years time times today tomorrow
market markets resolve resolves resolved resolution question touch point
""".split())
_MONTHS = set("""january february march april may june july august september october
november december jan feb mar apr jun jul aug sep sept oct nov dec""".split())
_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9\-\.&']*[A-Za-z0-9]|[A-Za-z]{3,}")


def keywords(question: str, k: int = 4) -> list[str]:
    """Deterministic search terms: proper nouns first, then other content words."""
    toks = _TOKEN.findall(question.replace("?", " "))
    seen, proper, other = set(), [], []
    for i, tok in enumerate(toks):
        low = tok.lower().strip(".'")
        if len(low) < 3 or low in _STOP or low in _MONTHS or low in seen:
            continue
        seen.add(low)
        (proper if tok[0].isupper() and i > 0 else other).append(tok.strip(".'"))
    return (proper + other)[:k]


def name_phrases(question: str, max_phrases: int = 3) -> list[str]:
    """Capitalised names in the question, for exact Wikipedia title lookup.
    Runs of consecutive capitalised words come first (e.g. "Nobel Prize"), then single names."""
    toks = []
    for seg in re.split(r"[,;:()?!\"/]", question):     # punctuation ends a name run
        toks += _TOKEN.findall(seg) + [","]
    runs, cur = [], []
    for tok in toks:
        low = tok.lower().strip(".'")
        if tok[0].isupper() and low not in _STOP and low not in _MONTHS and len(low) >= 2:
            cur.append(tok.strip(".'"))
        else:
            if cur:
                runs.append(cur)
            cur = []
    out = []
    for run in runs:
        if len(run) > 1:
            out.append(" ".join(run[:3]))
    for run in runs:
        for w in run:
            if len(w) >= 3:
                out.append(w)
    seen, uniq = set(), []
    for p in out:
        if p.lower() not in seen:
            seen.add(p.lower())
            uniq.append(p)
    return uniq[:max_phrases]


def _gdelt_ts(dt: datetime) -> str:
    return dt.strftime("%Y%m%d%H%M%S")


def _parse_seendate(s: str) -> int:
    return int(datetime.strptime(s, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc).timestamp() * 1000)


def evidence_id(url: str) -> str:
    return "E" + hashlib.sha256(url.encode()).hexdigest()[:10]


def filter_before(items: list[dict], t_ms: int) -> list[dict]:
    """The leakage gate: keep only items seen strictly before t."""
    return [it for it in items if it["seen_ms"] < t_ms]


def fetch(client: Client, question: str, t_ms: int, max_records: int = 75) -> dict:
    t = datetime.fromtimestamp(t_ms / 1000, tz=timezone.utc)
    start = t - timedelta(days=config.EVIDENCE_WINDOW_DAYS)
    end = t - timedelta(hours=config.GDELT_END_BUFFER_HOURS)
    terms = keywords(question)
    attempts = []
    for n in (len(terms), 2):
        q_terms = terms[:n]
        if not q_terms or (attempts and attempts[-1]["terms"] == q_terms):
            continue
        query = " ".join(f'"{w}"' if "-" in w or "." in w else w for w in q_terms) + " sourcelang:english"
        try:
            body = client.get_json("", {
                "query": query, "mode": "artlist", "format": "json",
                "maxrecords": max_records, "sort": "datedesc",
                "startdatetime": _gdelt_ts(start), "enddatetime": _gdelt_ts(end),
            })
        except RateLimited:
            raise                      # stop the crawl; this market is retried on the next run
        except FetchError as e:
            attempts.append({"terms": q_terms, "query": query, "error": str(e)[:200]})
            continue
        raw = body.get("articles", []) if isinstance(body, dict) else []
        items = []
        for a in raw:
            try:
                seen = _parse_seendate(a["seendate"])
            except (KeyError, ValueError):
                continue
            items.append({
                "id": evidence_id(a["url"]), "title": a.get("title", "").strip(),
                "url": a["url"], "domain": a.get("domain"),
                "language": a.get("language"), "seen_ms": seen,
            })
        kept = filter_before(items, t_ms)
        attempts.append({"terms": q_terms, "query": query, "returned": len(raw),
                         "dropped_at_or_after_t": len(items) - len(kept)})
        if kept:
            # De-duplicate by URL, newest first.
            uniq = {it["id"]: it for it in sorted(kept, key=lambda x: x["seen_ms"])}
            return {"items": sorted(uniq.values(), key=lambda x: -x["seen_ms"]), "attempts": attempts}
    return {"items": [], "attempts": attempts}
