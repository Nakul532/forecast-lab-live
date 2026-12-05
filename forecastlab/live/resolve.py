"""Resolution and scoring job for the live forecasts (Stage 4).

    python -m forecastlab.live.resolve [--live-dir live]

Stateless: every run re-reads all day files and re-checks every forecast market
on Manifold, so the track record can be reproduced by anyone from the day files
and Manifold's public API.

For each market resolved YES or NO:
  - MARKET: the price at the forecast time t, rebuilt from Manifold bets placed
    strictly before t (same rule as the backtest);
  - POOL: 0.38 x AI-blind + 0.62 x MARKET in logits; MARKET alone where the AI
    abstained (frozen Stage 3 rule);
  - BASE RATE: share of YES among reference markets in the same category that
    resolved before t (baselines.BaseRate).

Publishes live/track_record.json with AGGREGATES ONLY: no per-market prices or
outcomes, no question text (protocol §9, pending Manifold's reply). Resolved
market IDs are listed so anyone can check them. N/A and other resolutions are
counted separately and never scored.
"""

import argparse
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from .. import config, manifold, prices
from ..baselines import BaseRate
from ..http import Client
from ..report2 import boot_ci, brier, ece, logloss, pool
from .forecast import POOL_W

MIN_N_FOR_CI = 20
MIN_N_FOR_SCORES = 10   # below this an aggregate could reveal a single market's price


def load_forecasts(live_dir: Path) -> list[dict]:
    out = []
    for p in sorted(Path(live_dir).glob("????-??-??.json")):
        day = json.loads(p.read_text())
        for f in day.get("forecasts", []):
            out.append({**f, "day": day["date"]})
    return out


def iso_ms(s: str) -> int:
    return int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp() * 1000)


def reference_set(mc: Client) -> list[dict]:
    lite = {}
    for slug in config.TOPICS:
        for m in manifold.search_resolved_binary(mc, slug):
            lite.setdefault(m["id"], {**m, "_category": config.TOPICS[slug]})
    return [{"category": m["_category"], "resolution_ms": m["resolutionTime"],
             "y": 1 if m["resolution"] == "YES" else 0}
            for m in lite.values()
            if m.get("resolution") in ("YES", "NO") and m.get("resolutionTime")
            and (m.get("uniqueBettorCount") or 0) >= config.MIN_FINAL_BETTORS
            and (m.get("volume") or 0) >= config.MIN_FINAL_VOLUME]


def score_rows(rows: list[dict]) -> dict:
    """rows: {ai, abstain, market, base, y}. Aggregates only."""
    if not rows:
        return {"n": 0}
    ys = [r["y"] for r in rows]
    series = {
        "pool": [r["market"] if r["abstain"] or r["ai"] is None else pool(r["ai"], r["market"], POOL_W)
                 for r in rows],
        "market": [r["market"] for r in rows],
        "base_rate": [r["base"] for r in rows],
        "fifty": [0.5] * len(rows),
    }
    answered = [r for r in rows if r["ai"] is not None]
    out = {"n": len(rows), "yes_rate": round(sum(ys) / len(ys), 3),
           "brier": {k: round(brier(v, ys), 4) for k, v in series.items()},
           "log_loss": {k: round(logloss(v, ys), 4) for k, v in series.items()},
           "ece": {k: round(ece(v, ys), 4) for k in ("pool", "market") for v in [series[k]]}}
    if answered:
        ya = [r["y"] for r in answered]
        out["ai_blind"] = {"n": len(answered), "brier": round(brier([r["ai"] for r in answered], ya), 4),
                           "log_loss": round(logloss([r["ai"] for r in answered], ya), 4),
                           "abstention_rate": round(sum(bool(r["abstain"]) for r in answered) / len(answered), 3)}
    diffs = [(p - y) ** 2 - (m - y) ** 2 for p, m, y in zip(series["pool"], series["market"], ys)]
    out["pool_minus_market_brier"] = round(sum(diffs) / len(diffs), 4)
    if len(rows) >= MIN_N_FOR_CI:
        out["pool_minus_market_ci95"] = boot_ci(diffs)
    else:
        out["pool_minus_market_ci95"] = f"not reported below n = {MIN_N_FOR_CI}"
    return out


def run(live_dir: Path, mc: Client | None = None, reference: list[dict] | None = None,
        now: datetime | None = None) -> dict:
    now = now or datetime.now(timezone.utc)
    mc = mc or Client(config.MANIFOLD_API, config.MANIFOLD_MIN_INTERVAL_S, config.CACHE_DIR / "manifold",
                      read_cache=False)
    forecasts = load_forecasts(live_dir)
    if not forecasts:
        return {"scored": 0, "open": 0, "not_scored": {}, "note": "no forecasts yet"}
    base = BaseRate(reference if reference is not None else reference_set(mc))
    rows, open_ids, other = [], [], {}
    resolved_ids = []
    for f in forecasts:
        m = manifold.get_market(mc, f["market_id"])
        if not m.get("isResolved"):
            open_ids.append(f["market_id"])
            continue
        res = m.get("resolution")
        if res not in ("YES", "NO"):
            other[res or "unknown"] = other.get(res or "unknown", 0) + 1
            continue
        t_ms = iso_ms(f["forecast_time"])
        snap = prices.snapshot(manifold.get_bets(mc, f["market_id"]), t_ms)
        if snap.prob is None:
            other["no price at t"] = other.get("no price at t", 0) + 1
            continue
        rows.append({"ai": f.get("p_ai_blind"), "abstain": f.get("abstain"), "market": snap.prob,
                     "base": base.at(f["category"], t_ms)[0], "y": 1 if res == "YES" else 0,
                     "category": f["category"]})
        resolved_ids.append(f["market_id"])
    by_cat = {}
    for c in sorted({r["category"] for r in rows}):
        sub = [r for r in rows if r["category"] == c]
        sc = score_rows(sub)["brier"] if len(sub) >= MIN_N_FOR_SCORES else None
        by_cat[c] = ({"n": len(sub), "brier_pool": sc["pool"], "brier_market": sc["market"]} if sc else
                     {"n": len(sub), "note": f"fewer than {MIN_N_FOR_SCORES} resolved; not scored separately"})
    record = {
        "caveat": "Manifold is play money (mana). Aggregates only; no Manifold prices or question text "
                  "are published here.",
        "updated_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "primary": f"pool (w = {POOL_W} on AI-blind, logit; market alone where the AI abstains) vs market "
                   "price at t, paired bootstrap 95% interval; the pool beats the market only if the "
                   "interval is entirely below 0",
        "forecasts_total": len(forecasts), "still_open": len(open_ids),
        "resolved_scored": len(rows), "resolved_not_scored": other,
        "scores": score_rows(rows) if len(rows) >= MIN_N_FOR_SCORES else
                  f"not published until {MIN_N_FOR_SCORES} markets have resolved",
        "by_category": by_cat,
        "resolved_market_ids": sorted(resolved_ids),
        "recompute": "python -m forecastlab.live.resolve (reads the day files and Manifold's public API)",
    }
    (Path(live_dir) / "track_record.json").write_text(json.dumps(record, indent=1) + "\n")
    return {"scored": len(rows), "open": len(open_ids), "not_scored": other, "ots": upgrade(live_dir)}


def upgrade(live_dir: Path) -> str:
    """Complete pending OpenTimestamps proofs (they need a few hours to reach Bitcoin)."""
    if not shutil.which("ots"):
        return "ots tool not installed"
    done = 0
    for p in sorted(Path(live_dir).glob("*.json.ots")):
        r = subprocess.run(["ots", "upgrade", str(p)], capture_output=True, text=True)
        done += r.returncode == 0
        Path(str(p) + ".bak").unlink(missing_ok=True)
    return f"upgraded {done} proofs"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--live-dir", default=str(config.ROOT / "live"))
    a = ap.parse_args()
    print(json.dumps(run(Path(a.live_dir)), indent=1))
