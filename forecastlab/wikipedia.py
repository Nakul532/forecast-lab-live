"""Point-in-time background from English Wikipedia (MediaWiki Action API).

Rules (docs/protocol.md §4.2):
- For each candidate article we take the LATEST REVISION STRICTLY BEFORE t
  (rvstart = t - 1 s, rvdir=older) and re-check its timestamp < t.
  Articles with no revision before t (created after t) are dropped.
- We use the revision's raw wikitext and strip every template ({{...}}) and
  reference ourselves. Rendering an old revision through the parser would
  expand templates and Wikidata lookups in their CURRENT form, which leaks
  post-t data (e.g. infobox prices, "as of" figures). Raw text avoids that.
- Only the lead section is kept, capped at WIKI_MAX_CHARS.
- Candidates come first from DIRECT TITLE LOOKUP of names in the question
  (e.g. "OpenAI", "Nobel Prize"), resolved as of t (a title that was a
  redirect at t is followed as of t). This does not depend on today's search
  index. Remaining slots are filled from search.
- Known limit: search uses today's index, so WHICH search result is picked can
  reflect post-t edits, even though the text shown is the pre-t revision. Each
  item records how it was found (title lookup or search rank).
- Licence: Wikipedia text is CC BY-SA 4.0. Every item keeps a permanent
  link to the exact revision so it can be attributed.
"""

import hashlib
import re
from datetime import datetime, timezone

from . import config
from .evidence import keywords, name_phrases
from .http import Client, FetchError, RateLimited

LICENSE = "CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/)"


def _iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_ts(s: str) -> int:
    return int(datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp() * 1000)


def background_id(title: str, revid: int) -> str:
    return "W" + hashlib.sha256(f"{title}|{revid}".encode()).hexdigest()[:10]


def permalink(revid: int) -> str:
    return f"https://en.wikipedia.org/w/index.php?oldid={revid}"


def filter_before(items: list[dict], t_ms: int) -> list[dict]:
    """The leakage gate: keep only revisions saved strictly before t."""
    return [it for it in items if it["revision_ms"] < t_ms]


# ------------------------------------------------------------ wikitext -> text

_INNER_TEMPLATE = re.compile(r"\{\{[^{}]*\}\}")
_INNER_TABLE = re.compile(r"\{\|(?:(?!\{\||\|\}).)*\|\}", re.S)
_INNER_LINK = re.compile(r"\[\[([^\[\]]*)\]\]")
_DROP_LINK_NS = re.compile(r"^\s*:?\s*(file|image|category|media|wikipedia|wp|help|template|portal):", re.I)


def _repeat(pattern, repl, s):
    while True:
        s2 = pattern.sub(repl, s)
        if s2 == s:
            return s
        s = s2


def _link(m):
    inner = m.group(1)
    if _DROP_LINK_NS.match(inner):
        return ""
    return inner.split("|")[-1]


def lead_text(wikitext: str, max_chars: int = config.WIKI_MAX_CHARS) -> str:
    s = re.sub(r"<!--.*?-->", "", wikitext, flags=re.S)
    s = re.sub(r"<ref[^>/]*/>", "", s)
    s = re.sub(r"<ref[^>]*>.*?</ref>", "", s, flags=re.S)
    s = _repeat(_INNER_TEMPLATE, "", s)          # templates may carry current-day data: drop all
    s = _repeat(_INNER_TABLE, "", s)
    s = _repeat(_INNER_LINK, _link, s)
    s = re.split(r"\n==[^=]", "\n" + s, maxsplit=1)[0]   # lead section only
    s = re.sub(r"\[https?://\S+\s+([^\]]+)\]", r"\1", s)
    s = re.sub(r"\[https?://\S+\]", "", s)
    s = re.sub(r"<[^>]+>", "", s)
    s = re.sub(r"'{2,}", "", s)
    s = re.sub(r"^[\*#:;].*$", "", s, flags=re.M)   # list/indent lines (hatnotes, stray markup)
    s = re.sub(r"\(\s*[;,]?\s*\)", "", s)           # empty brackets left by removed templates
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\s*\n\s*", "\n", s).strip()
    if len(s) > max_chars:
        cut = s[:max_chars]
        end = cut.rfind(". ")
        s = cut[: end + 1] if end > max_chars // 2 else cut.rstrip() + "…"
    return s


# ------------------------------------------------------------ API calls

def _query(client: Client, params: dict) -> dict:
    body = client.get_json("", {**params, "format": "json", "formatversion": 2, "maxlag": 5})
    if isinstance(body, dict) and "error" in body:
        raise FetchError(f"MediaWiki error {body['error'].get('code')}: {body['error'].get('info', '')[:120]}")
    return body


def search(client: Client, terms: list[str], limit: int = config.WIKI_SEARCH_LIMIT) -> list[str]:
    body = _query(client, {"action": "query", "list": "search", "srsearch": " ".join(terms),
                           "srnamespace": 0, "srlimit": limit, "srprop": ""})
    return [r["title"] for r in body.get("query", {}).get("search", [])]


def revision_before(client: Client, title: str, t_ms: int) -> dict | None:
    """Latest revision of `title` saved strictly before t, or None if the page did not exist."""
    body = _query(client, {
        "action": "query", "prop": "revisions", "titles": title, "rvlimit": 1,
        "rvdir": "older", "rvstart": _iso(t_ms - 1000),
        "rvprop": "ids|timestamp|content", "rvslots": "main",
    })
    pages = body.get("query", {}).get("pages", [])
    if not pages or "revisions" not in pages[0]:
        return None
    rev = pages[0]["revisions"][0]
    return {"title": pages[0]["title"], "revid": rev["revid"], "revision_ms": _parse_ts(rev["timestamp"]),
            "wikitext": rev["slots"]["main"].get("content", "")}


_REDIRECT = re.compile(r"^\s*#redirect\s*\[\[([^\]|#]+)", re.I)


def fetch(client: Client, question: str, t_ms: int,
          max_articles: int = config.WIKI_MAX_ARTICLES) -> dict:
    terms = keywords(question)
    names = name_phrases(question)
    attempts, items, seen_titles = [], [], set()
    candidates = [("title", n) for n in names]

    def search_candidates():
        try:
            titles = search(client, terms) if terms else []
            if not titles and len(terms) > 2:
                titles = search(client, terms[:2])
                attempts.append({"terms": terms[:2], "retry": True})
        except RateLimited:
            raise
        except FetchError as e:
            attempts.append({"terms": terms, "error": str(e)[:200]})
            return []
        return [(f"search#{i}", t) for i, t in enumerate(titles, 1)]

    searched = False
    i = 0
    while len(items) < max_articles:
        if i >= len(candidates):
            if searched:
                break
            candidates += search_candidates()
            searched = True
            continue
        found_by, title = candidates[i]
        i += 1
        rec = {"found_by": found_by, "title": title}
        try:
            rev = revision_before(client, title, t_ms)
            m = _REDIRECT.match(rev["wikitext"]) if rev else None
            if m:                                    # at t this title was a redirect: follow it (as of t)
                rec["redirect_at_t"] = m.group(1).strip()
                rev = revision_before(client, rec["redirect_at_t"], t_ms)
        except RateLimited:
            raise
        except FetchError as e:
            attempts.append({**rec, "error": str(e)[:200]})
            continue
        if rev is None:
            attempts.append({**rec, "dropped": "no revision before t"})
            continue
        if rev["title"] in seen_titles:
            attempts.append({**rec, "dropped": "duplicate"})
            continue
        text = lead_text(rev["wikitext"])
        if len(text) < 200:
            attempts.append({**rec, "dropped": "lead too short (stub or disambiguation)"})
            continue
        seen_titles.add(rev["title"])
        items.append({
            "id": background_id(rev["title"], rev["revid"]), "title": rev["title"],
            "revision_id": rev["revid"], "revision_ms": rev["revision_ms"],
            "url": permalink(rev["revid"]), "license": LICENSE, "found_by": found_by, "text": text,
        })
        attempts.append({**rec, "kept": rev["revid"]})
    kept = filter_before(items, t_ms)
    if len(kept) != len(items):          # cannot happen with rvstart < t; the gate is belt-and-braces
        attempts.append({"dropped_at_or_after_t": len(items) - len(kept)})
    return {"terms": terms, "names": names, "items": kept, "attempts": attempts}
