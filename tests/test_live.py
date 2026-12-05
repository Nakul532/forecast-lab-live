"""Offline tests for the Stage 4 live pipeline (no network)."""

import io
import json
import urllib.error
from datetime import datetime, timezone

import pytest

from forecastlab.live import chain, forecast, resolve
from forecastlab.live.groq import DailyCapReached, Groq, GroqError, GroqRefused

DAY = 86_400_000
NOW = datetime(2026, 12, 4, 6, 0, tzinfo=timezone.utc)
NOW_MS = int(NOW.timestamp() * 1000)


# ---------------------------------------------------------------- hash chain

def test_chain_write_and_verify(tmp_path):
    h1 = chain.write_day(tmp_path, "2026-12-01", {"forecasts": [1]})
    h2 = chain.write_day(tmp_path, "2026-12-02", {"forecasts": [2]})
    assert chain.verify(tmp_path) == []
    d2 = json.loads((tmp_path / "2026-12-02.json").read_text())
    assert d2["prev_hash"] == h1 and chain.read_chain(tmp_path)[-1] == ("2026-12-02", h2)
    assert json.loads((tmp_path / "2026-12-01.json").read_text())["prev_hash"] == chain.GENESIS


def test_chain_detects_tampering(tmp_path):
    chain.write_day(tmp_path, "2026-12-01", {"p": 0.3})
    chain.write_day(tmp_path, "2026-12-02", {"p": 0.4})
    f = tmp_path / "2026-12-01.json"
    f.write_text(f.read_text().replace("0.3", "0.7"))
    assert any("hash mismatch" in p for p in chain.verify(tmp_path))


def test_chain_detects_rewritten_link_and_unlisted_file(tmp_path):
    chain.write_day(tmp_path, "2026-12-01", {})
    (tmp_path / "2026-12-03.json").write_text("{}")
    assert any("not in chain" in p for p in chain.verify(tmp_path))


def test_chain_refuses_overwrite_and_backdating(tmp_path):
    chain.write_day(tmp_path, "2026-12-02", {})
    with pytest.raises(FileExistsError):
        chain.write_day(tmp_path, "2026-12-02", {})
    with pytest.raises(ValueError):
        chain.write_day(tmp_path, "2026-12-01", {})


# ---------------------------------------------------------------- Groq client

def _reply(content='{"x": 1}'):
    return {"choices": [{"message": {"content": content}}]}


def _http_error(code):
    return urllib.error.HTTPError("u", code, "msg", {}, io.BytesIO(b"detail"))


def test_groq_daily_cap():
    g = Groq(api_key="k", cap=2, post=lambda body: _reply(), sleep=lambda s: None)
    g.chat([], {}), g.chat([], {})
    with pytest.raises(DailyCapReached):
        g.chat([], {})
    assert g.calls == 2


def _http_429(msg):
    return urllib.error.HTTPError("u", 429, "msg", {}, io.BytesIO(msg.encode()))


def test_groq_per_minute_limit_waits_once_then_stops():
    calls, slept = [], []

    def post(body):
        calls.append(body)
        raise _http_429('{"error":{"message":"Rate limit in organization `org_ABC123` on tokens per minute (TPM)"}}')
    g = Groq(api_key="k", post=post, sleep=slept.append)
    with pytest.raises(GroqRefused) as e:
        g.chat([], {})
    assert len(calls) == 2 and 60.0 in slept
    assert "org_" not in str(e.value) and "tokens per minute" in str(e.value)


def test_groq_per_minute_limit_recovers():
    replies = [_http_429("tokens per minute (TPM)"), _reply()]

    def post(body):
        r = replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r
    assert Groq(api_key="k", post=post, sleep=lambda s: None).chat([], {}) == '{"x": 1}'


def test_groq_429_stops_without_retry():
    calls = []

    def post(body):
        calls.append(body)
        raise _http_429("Rate limit reached on tokens per day (TPD)")
    g = Groq(api_key="k", post=post, sleep=lambda s: None)
    with pytest.raises(GroqRefused):
        g.chat([], {})
    assert len(calls) == 1


def test_groq_retries_5xx_once_then_errors():
    calls = []

    def post(body):
        calls.append(body)
        raise _http_error(503)
    g = Groq(api_key="k", post=post, sleep=lambda s: None)
    with pytest.raises(GroqError):
        g.chat([], {})
    assert len(calls) == 2


def test_groq_request_pins_model_and_strict_schema():
    seen = {}
    g = Groq(api_key="k", post=lambda b: seen.update(b) or _reply(), sleep=lambda s: None)
    g.chat([{"role": "user", "content": "hi"}], {"type": "object"})
    assert seen["model"] == "openai/gpt-oss-120b" and seen["reasoning_effort"] == "low"
    assert seen["response_format"]["json_schema"]["strict"] is True


# ---------------------------------------------------------------- selection

def _lite(i, cat_slug="ai", close_days=30, traders=15, q="Will X happen?"):
    return {"id": f"m{i:03d}", "question": q, "outcomeType": "BINARY", "token": "MANA",
            "isResolved": False, "closeTime": NOW_MS + close_days * DAY, "uniqueBettorCount": traders,
            "groupSlugs": [cat_slug], "url": f"https://manifold.markets/u/m{i:03d}"}


class FakeManifold:
    def __init__(self, markets):
        self.markets = {m["id"]: m for m in markets}

    def get_json(self, path, params=None, **kw):
        if path == "/search-markets":
            return [m for m in self.markets.values() if params["topicSlug"] in m["groupSlugs"]]
        if path.startswith("/market/"):
            return self.markets[path.split("/")[-1]]
        raise AssertionError(path)


def test_lite_filters():
    assert forecast.lite_ok(_lite(1), NOW_MS)
    assert not forecast.lite_ok(_lite(1, close_days=3), NOW_MS)      # closes too soon
    assert not forecast.lite_ok(_lite(1, close_days=120), NOW_MS)    # too far out
    assert not forecast.lite_ok(_lite(1, traders=5), NOW_MS)
    assert not forecast.lite_ok(_lite(1, q="Will the president sign it?"), NOW_MS)


def test_selection_deterministic_and_excludes():
    ms = [_lite(i) for i in range(30)] + [_lite(100, cat_slug="finance")]
    ms.append({**_lite(101), "groupSlugs": ["ai", "us-politics"]})     # excluded tag
    fm = FakeManifold(ms)
    a, sel = forecast.select_markets(fm, "2026-12-04", NOW_MS, exclude={"m000"}, n=10)
    b, _ = forecast.select_markets(fm, "2026-12-04", NOW_MS, exclude={"m000"}, n=10)
    assert [m["id"] for m in a] == [m["id"] for m in b] and len(a) == 10
    ids = {m["id"] for m in a}
    assert "m000" not in ids and "m101" not in ids
    c, _ = forecast.select_markets(fm, "2026-12-05", NOW_MS, exclude=set(), n=10)
    assert [m["id"] for m in c] != [m["id"] for m in a]                # seeded by date


def test_forecasted_ids_read_from_day_files(tmp_path):
    chain.write_day(tmp_path, "2026-12-01", {"forecasts": [{"market_id": "abc"}]})
    assert forecast.forecasted_ids(tmp_path) == {"abc"}


# ---------------------------------------------------------------- day file

def test_skipped_day_is_recorded_in_chain(tmp_path):
    class Refusing(Groq):
        pass

    def post(body):
        raise _http_error(429)
    groq = Refusing(api_key="k", post=post, sleep=lambda s: None)
    ms = [_lite(i) for i in range(12)]
    fm = FakeManifold(ms)

    def bets_then_refuse(*a, **k):
        return [{"createdTime": NOW_MS - DAY, "probAfter": 0.4, "userId": "u", "amount": 10}]
    import forecastlab.manifold as mf
    orig_bets = mf.get_bets
    mf.get_bets = bets_then_refuse
    try:
        class NoWiki:
            read_cache = True
        import forecastlab.wikipedia as wk
        orig_fetch = wk.fetch
        wk.fetch = lambda c, q, t: {"items": []}
        out = forecast.run(tmp_path, n=10, groq=groq, mc=fm, wc=NoWiki(), noaa={}, now=NOW)
    finally:
        mf.get_bets = orig_bets
        wk.fetch = orig_fetch
    assert out["status"] == "skipped" and "GroqRefused" in out["reason"]
    day = json.loads((tmp_path / "2026-12-04.json").read_text())
    assert day["forecasts"] == [] and "play money" in day["caveat"]
    assert chain.verify(tmp_path) == []
    assert forecast.run(tmp_path, n=10, groq=groq, mc=fm, now=NOW)["status"] == "already done"


def test_public_row_has_no_price_or_question(tmp_path, monkeypatch):
    monkeypatch.setattr(forecast, "PRIVATE_DIR", tmp_path / "private")
    m = {**_lite(1), "question": "Will SECRETWORD ship by March?", "category": "tech"}
    monkeypatch.setattr(forecast.manifold, "get_bets",
                        lambda c, i: [{"createdTime": NOW_MS - DAY, "probAfter": 0.8123, "userId": "u", "amount": 5}])
    monkeypatch.setattr(forecast.wikipedia, "fetch", lambda c, q, t: {"items": []})
    reply = json.dumps({"probability": 0.3, "abstain": False, "cited_ids": [],
                        "rationale": "SECRETWORD seems unlikely by March."})
    groq = Groq(api_key="k", post=lambda b: _reply(reply), sleep=lambda s: None)
    row = forecast.forecast_market(m, None, None, {}, groq)
    text = json.dumps(row)
    assert "SECRETWORD" not in text and "0.8123" not in text and "market_prob" not in text
    assert row["p_ai_blind"] == 0.3 and row["n_samples_ok"] == 5 and row["rationale_sha256"]
    assert (tmp_path / "private").exists()        # full record kept locally only


# ---------------------------------------------------------------- resolution

def test_resolution_scoring_aggregates_only(tmp_path):
    t = "2026-12-01T06:00:00Z"
    t_ms = resolve.iso_ms(t)
    fcs = []
    markets = {}
    for i in range(12):
        mid = f"r{i}"
        fcs.append({"market_id": mid, "category": "tech", "forecast_time": t,
                    "p_ai_blind": 0.2 if i % 2 else 0.7, "abstain": i == 0})
        markets[mid] = {"id": mid, "isResolved": True, "resolution": "YES" if i % 3 == 0 else "NO"}
    fcs.append({"market_id": "na", "category": "tech", "forecast_time": t, "p_ai_blind": 0.5, "abstain": False})
    markets["na"] = {"id": "na", "isResolved": True, "resolution": "CANCEL"}
    fcs.append({"market_id": "open", "category": "tech", "forecast_time": t, "p_ai_blind": 0.5, "abstain": False})
    markets["open"] = {"id": "open", "isResolved": False}
    chain.write_day(tmp_path, "2026-12-01", {"forecasts": fcs})

    class FM:
        def get_json(self, path, params=None, **kw):
            if path.startswith("/market/"):
                return markets[path.split("/")[-1]]
            if path == "/bets":
                return [{"createdTime": t_ms - 1000, "probAfter": 0.61, "userId": "u", "amount": 5},
                        {"createdTime": t_ms + 1000, "probAfter": 0.99, "userId": "u", "amount": 5}]
            raise AssertionError(path)

    ref = [{"category": "tech", "resolution_ms": t_ms - (k + 1) * DAY, "y": k % 2} for k in range(40)]
    out = resolve.run(tmp_path, mc=FM(), reference=ref, now=NOW)
    assert out["scored"] == 12 and out["open"] == 1 and out["not_scored"] == {"CANCEL": 1}
    rec = json.loads((tmp_path / "track_record.json").read_text())
    s = rec["scores"]
    ys = [1 if i % 3 == 0 else 0 for i in range(12)]
    # market price is the bet before t (0.61), never the later 0.99
    assert s["brier"]["market"] == round(sum((0.61 - y) ** 2 for y in ys) / 12, 4)
    assert isinstance(s["pool_minus_market_ci95"], str)          # n < 20: no interval
    assert "0.61" not in json.dumps(rec)                         # no prices published
    assert chain.verify(tmp_path) == []                          # track record is outside the chain


def test_resolution_withholds_scores_below_minimum(tmp_path):
    t = "2026-12-01T06:00:00Z"
    chain.write_day(tmp_path, "2026-12-01", {"forecasts": [
        {"market_id": "a", "category": "tech", "forecast_time": t, "p_ai_blind": 0.3, "abstain": False}]})

    class FM:
        def get_json(self, path, params=None, **kw):
            if path == "/bets":
                return [{"createdTime": resolve.iso_ms(t) - 1, "probAfter": 0.5, "userId": "u", "amount": 1}]
            return {"id": "a", "isResolved": True, "resolution": "YES"}
    resolve.run(tmp_path, mc=FM(), reference=[], now=NOW)
    rec = json.loads((tmp_path / "track_record.json").read_text())
    assert isinstance(rec["scores"], str) and rec["resolved_scored"] == 1
