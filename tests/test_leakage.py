"""Leakage tests (offline). These must pass before any data reaches the model."""

import pytest

from forecastlab import config, evidence, leakage, prices, timing

DAY = 86_400_000
T0 = config.MODEL_RELEASE_MS + 100 * DAY


def market(**kw):
    m = {"id": "m1", "question": "Will Acme ship Widget 2 by June?", "createdTime": T0 - 60 * DAY,
         "closeTime": T0, "resolutionTime": T0 + DAY, "resolution": "YES"}
    m.update(kw)
    return m


# ---- forecast-time rules

def test_scheduled_rule_uses_close_minus_7d():
    tm = timing.forecast_time(market(), timing.SCHEDULED)
    assert tm.t_ms == T0 - 7 * DAY and tm.reason == "ok"


def test_scheduled_rule_excludes_overwritten_close():
    # Early resolution: Manifold sets closeTime = resolutionTime, original date lost.
    m = market(closeTime=T0 - 3 * DAY, resolutionTime=T0 - 3 * DAY)
    tm = timing.forecast_time(m, timing.SCHEDULED)
    assert tm.t_ms is None and "overwritten" in tm.reason


def test_min_rule_ties_t_to_resolution():
    m = market(closeTime=T0 - 3 * DAY, resolutionTime=T0 - 3 * DAY)
    assert timing.forecast_time(m, timing.MIN).t_ms == T0 - 10 * DAY


def test_market_resolved_before_t_is_dropped():
    # Manifold caps closeTime at resolutionTime, so this can't occur in real data;
    # the guard still has to hold if the API ever returns it.
    m = market(closeTime=T0, resolutionTime=T0 - 8 * DAY)
    assert timing.forecast_time(m, timing.SCHEDULED).t_ms is None
    # MIN measures from the resolution itself, so its t is always before resolution.
    assert timing.forecast_time(m, timing.MIN).t_ms < m["resolutionTime"]


def test_market_created_after_t_is_dropped():
    assert timing.forecast_time(market(createdTime=T0 - 2 * DAY), timing.SCHEDULED).t_ms is None


# ---- price snapshot

def bet(ms, prob, user="u"):
    return {"createdTime": ms, "probAfter": prob, "userId": user, "amount": 10}


def test_snapshot_ignores_bets_at_or_after_t():
    t = T0
    bets = [bet(t - 2, 0.30, "a"), bet(t - 1, 0.40, "b"), bet(t, 0.99, "c"), bet(t + 1, 0.01, "d")]
    s = prices.snapshot(bets, t)
    assert s.prob == 0.40 and s.last_bet_ms == t - 1 and s.bettors_before_t == 2
    leakage.check_snapshot(s.last_bet_ms, t)


def test_snapshot_guard_rejects_future_bet():
    with pytest.raises(leakage.LeakageError):
        leakage.check_snapshot(T0, T0)


def test_snapshot_ignores_redemptions():
    bets = [bet(T0 - 5, 0.3), {**bet(T0 - 1, 0.9), "isRedemption": True}]
    assert prices.snapshot(bets, T0).prob == 0.3


# ---- evidence gate

def item(seen_ms, url="https://x.test/a"):
    return {"id": evidence.evidence_id(url), "title": "t", "url": url, "domain": "x.test", "seen_ms": seen_ms}


def test_evidence_filter_drops_at_and_after_t():
    items = [item(T0 - 1, "u1"), item(T0, "u2"), item(T0 + DAY, "u3")]
    assert [i["id"] for i in evidence.filter_before(items, T0)] == [evidence.evidence_id("u1")]


def test_canary_future_items_never_reach_model_input():
    """Canary: plant items whose titles state the answer, dated at/after t."""
    planted = [item(T0, "canary-at-t"), item(T0 + 3 * DAY, "canary-after")]
    for p in planted:
        p["title"] = "CANARY: Acme shipped Widget 2 (resolves YES)"
    good = item(T0 - DAY, "ok")
    rec = leakage.build_model_input(market(), T0, 0.5, planted + [good])
    assert [e["id"] for e in rec["evidence"]] == [good["id"]]
    assert "CANARY" not in str(rec)


def test_check_rejects_evidence_dated_at_t():
    rec = leakage.build_model_input(market(), T0, 0.5, [])
    rec["evidence"].append({"id": "E1", "title": "x", "domain": "d", "seen": leakage.iso(T0)})
    with pytest.raises(leakage.LeakageError):
        leakage.check_model_input(rec, T0)


# ---- model input contains no outcome information

def test_model_input_has_only_allowlisted_fields():
    m = market(description="Resolved YES on ...", probability=0.97, volume=1e5, uniqueBettorCount=80)
    rec = leakage.build_model_input(m, T0, 0.42, [item(T0 - 1)])
    assert set(rec) == leakage.MODEL_INPUT_FIELDS
    assert "Resolved YES" not in str(rec) and "0.97" not in str(rec)


def test_check_rejects_forbidden_fields():
    rec = leakage.build_model_input(market(), T0, 0.5, [])
    rec["resolution"] = "YES"
    with pytest.raises(leakage.LeakageError):
        leakage.check_model_input(rec, T0)


def test_window_guard():
    leakage.check_market_window(market())
    with pytest.raises(leakage.LeakageError):
        leakage.check_market_window(market(resolutionTime=config.MODEL_RELEASE_MS))
