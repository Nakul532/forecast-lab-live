"""Daily live forecast job (Stage 4).

    python -m forecastlab.live.forecast [--live-dir live] [--n 10]

1. Select N open markets with the backtest's rules (binary, mana, our six
   categories, no politics or sensitive topics, 10+ traders, closing in 7-90
   days, never forecast before). Selection is seeded by the date.
2. For each, at forecast time t (now): market price rebuilt from bets before t
   (needed only for the leakage-checked input; the blind prompt never shows it),
   Wikipedia as of t, NOAA where relevant. No GDELT.
3. Frozen Stage 3 forecaster: market-blind AI, prompt v2, mean of 5 samples,
   majority abstain. The pool (w = 0.38, market fallback on abstain) is
   computed at scoring time from Manifold's own bet history, so the public file
   holds only OUR numbers and no Manifold prices (protocol §9, pending
   Manifold's reply).
4. Write live/DATE.json into the hash chain (always, even on a skipped or
   partial day), then stamp it with OpenTimestamps if the `ots` tool exists.
"""

import argparse
import hashlib
import json
import random
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from .. import config, forecaster, leakage, manifold, prices, select, structured, wikipedia
from ..http import Client, FetchError, noaa_client, wikipedia_client
from ..stage2 import ABSTAIN_MAJORITY, N_AVG, aggregate
from . import chain
from .groq import DailyCapReached, Groq, GroqError, GroqRefused

DAY_MS = 86_400_000
N_DEFAULT = 10
CLOSE_MIN_DAYS, CLOSE_MAX_DAYS = 7, 90
MIN_TRADERS = config.MIN_BETTORS_BEFORE_T
FULL_FETCH_POOL = 40
POOL_W = 0.38
PRIVATE_DIR = config.DATA_DIR / "live_private"
CODE_FILES = ["forecastlab/forecaster.py", "forecastlab/leakage.py", "forecastlab/stage2.py",
              "forecastlab/wikipedia.py", "forecastlab/structured.py", "forecastlab/noaa.py",
              "forecastlab/live/forecast.py", "forecastlab/live/groq.py", "forecastlab/live/chain.py"]


def code_hash() -> str:
    h = hashlib.sha256()
    for f in CODE_FILES:
        h.update(f.encode() + b"\0" + (config.ROOT / f).read_bytes() + b"\0")
    return h.hexdigest()


def forecasted_ids(live_dir: Path) -> set[str]:
    ids = set()
    for p in Path(live_dir).glob("????-??-??.json"):
        ids |= {f["market_id"] for f in json.loads(p.read_text()).get("forecasts", [])}
    return ids


def lite_ok(m: dict, now_ms: int) -> bool:
    close = m.get("closeTime") or 0
    return (m.get("outcomeType") == "BINARY" and m.get("token", "MANA") == "MANA"
            and not m.get("isResolved")
            and now_ms + CLOSE_MIN_DAYS * DAY_MS <= close <= now_ms + CLOSE_MAX_DAYS * DAY_MS
            and (m.get("uniqueBettorCount") or 0) >= MIN_TRADERS
            and not select._EXCLUDED_RE.search(m.get("question") or ""))


def full_ok(m: dict) -> str | None:
    if set(m.get("groupSlugs") or []) & config.EXCLUDED_SLUGS:
        return "excluded tag"
    if select._EXCLUDED_RE.search(m.get("question") or ""):
        return "excluded keyword"
    if select.category_of(m.get("groupSlugs")) is None:
        return "no category"
    return None


def select_markets(mc: Client, date: str, now_ms: int, exclude: set[str], n: int) -> tuple[list[dict], dict]:
    lite = {}
    for slug in config.TOPICS:
        page = mc.get_json("/search-markets", {"term": "", "filter": "open", "contractType": "BINARY",
                                               "topicSlug": slug, "sort": "newest", "limit": 1000})
        for m in page or []:
            lite.setdefault(m["id"], m)
    cands = sorted((m for m in lite.values() if m["id"] not in exclude and lite_ok(m, now_ms)),
                   key=lambda m: m["id"])
    seed = int(date.replace("-", ""))
    random.Random(seed).shuffle(cands)
    pool, reasons = [], {}
    for m in cands[:FULL_FETCH_POOL]:
        full = manifold.get_market(mc, m["id"])
        r = full_ok(full) or (None if lite_ok(full, now_ms) else "changed since search")
        if r:
            reasons[r] = reasons.get(r, 0) + 1
            continue
        full["category"] = select.category_of(full.get("groupSlugs"))
        pool.append(full)
    chosen = select.stratified_sample(pool, n, seed=seed)
    return chosen, {"open_candidates": len(cands), "full_fetched": min(len(cands), FULL_FETCH_POOL),
                    "eligible": len(pool), "excluded": reasons}


def ask(groq: Groq, user: str, valid_ids: set) -> dict:
    """One sample, one retry on a malformed reply. Never filled in."""
    errors = []
    for _ in range(2):
        try:
            content = groq.chat(forecaster.messages(user), forecaster.SCHEMA)
        except GroqError as e:
            errors.append(str(e)[:200])
            continue
        try:
            return {"ok": True, **forecaster.parse(content, valid_ids)}
        except forecaster.ParseError as e:
            errors.append(str(e)[:200])
    return {"ok": False, "errors": errors}


def forecast_market(m: dict, mc: Client, wc: Client, noaa: dict, groq: Groq) -> dict:
    t_ms = int(time.time() * 1000)
    bets = manifold.get_bets(mc, m["id"])
    snap = prices.snapshot(bets, t_ms)
    if snap.prob is None:
        return {"market_id": m["id"], "skipped": "no bets before t"}
    wiki = wikipedia.fetch(wc, m["question"], t_ms)
    data = structured.fetch(m["question"], t_ms, noaa)
    rec = leakage.build_model_input(m, t_ms, snap.prob, [], wiki["items"], data["items"])
    user = forecaster.render(rec, market_aware=False, arm="A")
    samples = []
    for _ in range(N_AVG):
        samples.append(ask(groq, user, forecaster.evidence_ids(rec)))
    agg = aggregate(samples)
    ok = [s for s in samples if s["ok"]]
    row = {
        "market_id": m["id"], "url": m.get("url"), "category": m["category"],
        "forecast_time": rec["forecast_time"],
        "inputs_sha256": hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest(),
        "p_ai_blind": round(agg["probability"], 4) if agg["ok"] else None,
        "abstain": agg.get("abstain"), "abstain_votes": agg.get("abstain_votes"),
        "n_samples_ok": len(ok), "sample_probabilities": [round(s["probability"], 4) for s in ok],
        # Rationales can restate the question text, which is not published until Manifold
        # replies (protocol §9). The hash commits to them; the text stays in the private log.
        "rationale_sha256": hashlib.sha256(json.dumps([s["rationale"] for s in ok]).encode()).hexdigest()
                            if ok else None,
        "cited_ids": sorted({c for s in ok for c in s["cited_ids"]}),
        "wikipedia_revisions": [it["url"] for it in wiki["items"]],
        "structured_sources": [d["source"] for d in data["items"]],
        "errors": [e[:60] for s in samples if not s["ok"] for e in s["errors"]],
    }
    private_log(m, rec, samples, row)
    return row


def private_log(m: dict, rec: dict, samples: list[dict], row: dict) -> None:
    """Full record (question, price at t, rationales) for local inspection only: data/ is
    git-ignored and never published."""
    PRIVATE_DIR.mkdir(parents=True, exist_ok=True)
    with open(PRIVATE_DIR / f"{rec['forecast_time'][:10]}.jsonl", "a") as f:
        f.write(json.dumps({"market_id": m["id"], "input": rec, "samples": samples,
                            "public_row": row}) + "\n")


def stamp(path: Path) -> str:
    if not shutil.which("ots"):
        return "ots tool not installed"
    r = subprocess.run(["ots", "stamp", str(path)], capture_output=True, text=True)
    return "stamped" if r.returncode == 0 else f"ots failed: {r.stderr.strip()[:200]}"


def run(live_dir: Path, n: int = N_DEFAULT, groq: Groq | None = None, mc: Client | None = None,
        wc: Client | None = None, noaa: dict | None = None, now: datetime | None = None) -> dict:
    now = now or datetime.now(timezone.utc)
    date = now.strftime("%Y-%m-%d")
    if (Path(live_dir) / f"{date}.json").exists():
        return {"status": "already done", "date": date}
    payload = {
        "caveat": "Manifold is play money (mana). Forecasts only; Manifold prices are not published here.",
        "created_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "forecaster": {"model": "openai/gpt-oss-120b", "provider": "groq", "reasoning_effort": "low",
                       "prompt_version": forecaster.PROMPT_VERSION, "samples": N_AVG,
                       "abstain": f"majority ({ABSTAIN_MAJORITY} of {N_AVG})", "market_blind": True,
                       "pool": f"computed at scoring: w = {POOL_W} on AI, market price at t rebuilt from "
                               "Manifold bets; market alone where the AI abstains",
                       "evidence": "Wikipedia as of t, NOAA where relevant; no news (GDELT not used)",
                       "code_sha256": code_hash()},
        "status": "ok", "forecasts": [], "skipped_markets": [],
    }
    try:
        groq = groq or Groq()
        mc = mc or Client(config.MANIFOLD_API, config.MANIFOLD_MIN_INTERVAL_S, config.CACHE_DIR / "manifold",
                          read_cache=False)
        wc = wc or wikipedia_client()
        wc.read_cache = False
        noaa = noaa or {"hurdat2": noaa_client(config.NHC_HURDAT2_URL), "spc": noaa_client(config.SPC_REPORTS_URL)}
        chosen, sel = select_markets(mc, date, int(now.timestamp() * 1000), forecasted_ids(live_dir), n)
        payload["selection"] = sel
        if len(chosen) < n:
            payload["status"] = "partial"
            payload["note"] = f"only {len(chosen)} eligible markets found"
        for m in chosen:
            row = forecast_market(m, mc, wc, noaa, groq)
            if "skipped" in row:
                payload["skipped_markets"].append(row)
            else:
                payload["forecasts"].append(row)
    except (GroqRefused, DailyCapReached, FetchError) as e:
        payload["status"] = "partial" if payload["forecasts"] else "skipped"
        # Groq messages are already reduced to the kind of limit; fetch errors can carry URLs
        # with question words, so only the kind of failure is published.
        detail = str(e)[:120] if isinstance(e, (GroqRefused, DailyCapReached)) else "data fetch failed"
        payload["reason"] = f"{type(e).__name__}: {detail}"
    except SystemExit as e:                       # missing key or contact: record and stop cleanly
        payload["status"] = "skipped"
        payload["reason"] = str(e)
    payload["calls_made"] = groq.calls if isinstance(groq, Groq) else 0
    h = chain.write_day(live_dir, date, payload)
    ots = stamp(Path(live_dir) / f"{date}.json")
    return {"date": date, "status": payload["status"], "forecasts": len(payload["forecasts"]),
            "sha256": h, "timestamp": ots, "reason": payload.get("reason")}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--live-dir", default=str(config.ROOT / "live"))
    ap.add_argument("--n", type=int, default=N_DEFAULT)
    a = ap.parse_args()
    print(json.dumps(run(Path(a.live_dir), a.n), indent=1))
