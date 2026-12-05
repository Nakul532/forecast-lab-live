"""Wikipedia point-in-time tests (offline, with a fake MediaWiki API)."""

import pytest

from forecastlab import config, leakage, wikipedia
from forecastlab.wikipedia import _iso

DAY = 86_400_000
T0 = config.MODEL_RELEASE_MS + 100 * DAY
LONG = "Acme Corporation is a fictional maker of widgets. " * 8


class FakeWiki:
    """Answers list=search and prop=revisions from a fixed table of revisions."""

    def __init__(self, titles, revisions, honour_rvstart=True):
        self.titles = titles
        self.revisions = revisions            # title -> [(timestamp_ms, revid, wikitext)], any order
        self.honour_rvstart = honour_rvstart  # False simulates an API that ignores rvstart
        self.calls = []

    def get_json(self, path, params):
        self.calls.append(params)
        if params.get("list") == "search":
            return {"query": {"search": [{"title": t} for t in self.titles]}}
        title = params["titles"]
        revs = sorted(self.revisions.get(title, []), reverse=True)
        if self.honour_rvstart:
            revs = [r for r in revs if _iso(r[0]) <= params["rvstart"]]
        if not revs:
            return {"query": {"pages": [{"title": title, "missing": True}]}}
        ts, revid, text = revs[0]
        return {"query": {"pages": [{"title": title, "revisions": [
            {"revid": revid, "timestamp": _iso(ts), "slots": {"main": {"content": text}}}]}]}}


def market():
    return {"id": "m1", "question": "Will Acme ship Widget 2 by June?"}


def test_revision_requested_strictly_before_t():
    api = FakeWiki(["Acme"], {"Acme": [(T0 - DAY, 1, LONG)]})
    wikipedia.fetch(api, market()["question"], T0)
    rv = [c for c in api.calls if c.get("prop") == "revisions"]
    assert rv and all(c["rvstart"] < _iso(T0) and c["rvdir"] == "older" for c in rv)


def test_every_revision_timestamp_is_before_t():
    """Pre-t, at-t and post-t revisions exist; only the latest pre-t one may be used."""
    api = FakeWiki(["Acme", "Widget"], {
        "Acme": [(T0 - 5 * DAY, 1, LONG), (T0 - DAY, 2, LONG), (T0, 3, "CANARY " + LONG),
                 (T0 + DAY, 4, "CANARY " + LONG)],
        "Widget": [(T0 - 2 * DAY, 7, LONG)],
    })
    res = wikipedia.fetch(api, market()["question"], T0)
    assert res["items"] and all(it["revision_ms"] < T0 for it in res["items"])
    assert [it["revision_id"] for it in res["items"]] == [2, 7]


def test_gate_drops_post_t_revisions_even_if_api_ignores_rvstart():
    api = FakeWiki(["Acme"], {"Acme": [(T0 - DAY, 1, LONG), (T0 + DAY, 2, "CANARY " + LONG)]},
                   honour_rvstart=False)
    res = wikipedia.fetch(api, market()["question"], T0)
    assert res["items"] == []
    rec = leakage.build_model_input(market(), T0, 0.5, [], res["items"])
    assert "CANARY" not in str(rec)


def test_article_created_after_t_is_dropped():
    api = FakeWiki(["Acme"], {"Acme": [(T0 + DAY, 1, LONG)]})
    res = wikipedia.fetch(api, market()["question"], T0)
    assert res["items"] == [] and res["attempts"][0]["dropped"] == "no revision before t"


def test_redirect_is_followed_as_of_t():
    api = FakeWiki(["Acme Corp"], {
        "Acme Corp": [(T0 - DAY, 1, "#REDIRECT [[Acme]]")],
        "Acme": [(T0 - 3 * DAY, 5, LONG), (T0 + DAY, 6, "CANARY " + LONG)],
    })
    res = wikipedia.fetch(api, market()["question"], T0)
    assert [it["revision_id"] for it in res["items"]] == [5]


def test_model_input_check_rejects_background_at_t():
    rec = leakage.build_model_input(market(), T0, 0.5, [])
    rec["background"].append({"id": "W1", "title": "x", "revision_time": leakage.iso(T0), "text": "y"})
    with pytest.raises(leakage.LeakageError):
        leakage.check_model_input(rec, T0)


def test_build_model_input_filters_background_at_or_after_t():
    bg = [{"id": "W1", "title": "a", "revision_ms": T0 - 1, "text": "ok"},
          {"id": "W2", "title": "b", "revision_ms": T0, "text": "CANARY"}]
    rec = leakage.build_model_input(market(), T0, 0.5, [], bg)
    assert [b["id"] for b in rec["background"]] == ["W1"] and "CANARY" not in str(rec)


def test_lead_text_drops_templates_refs_and_later_sections():
    wt = ("{{Infobox company|price={{Current price|ACME}}}}\n"
          "'''Acme''' is a [[Widget (device)|widget]] maker{{as of|2026}}.<ref>{{cite web|url=x}}</ref> "
          "[[File:Acme.png|thumb|Logo]]It was founded in 1949.[[Category:Firms]]\n"
          "== History ==\nLater section text.")
    out = wikipedia.lead_text(wt)
    assert out == "Acme is a widget maker. It was founded in 1949."


def test_direct_title_lookup_comes_before_search():
    """Names in the question are looked up as titles (as of t) before today's search index is used."""
    api = FakeWiki(["Future Product (2027)", "Acme"], {
        "Acme": [(T0 - DAY, 1, LONG)], "Widget": [(T0 - DAY, 2, LONG)],
        "Future Product (2027)": [(T0 + DAY, 3, "CANARY " + LONG)],
    })
    res = wikipedia.fetch(api, market()["question"], T0)
    assert [(it["title"], it["found_by"]) for it in res["items"]] == [("Acme", "title"), ("Widget", "title")]
    assert not any(c.get("list") == "search" for c in api.calls)   # two slots filled, search never needed


def test_search_fills_slots_left_by_title_lookup():
    api = FakeWiki(["Gadget"], {"Acme": [(T0 + DAY, 1, LONG)], "Gadget": [(T0 - DAY, 9, LONG)]})
    res = wikipedia.fetch(api, market()["question"], T0)
    assert [(it["title"], it["found_by"]) for it in res["items"]] == [("Gadget", "search#1")]
