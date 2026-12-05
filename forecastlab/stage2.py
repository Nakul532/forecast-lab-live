"""Stage 2 runner (dev split only). See docs/protocol.md §7.

    python -m forecastlab.stage2 split            # seeded 100 dev / 300 test split
    python -m forecastlab.stage2 credits          # remaining OpenRouter credit
    python -m forecastlab.stage2 probe            # what date does the model see? (2 calls)
    python -m forecastlab.stage2 canary           # 20 knowledge canaries + fixed pass/fail rule
    python -m forecastlab.stage2 run NAME [LIMIT] # NAME: blind | aware | dateA2 | dateB | dateC
    python -m forecastlab.stage2 multi NAME       # NAME: blind5 (10 samples) | aware5 (5 samples), prompt v2
    python -m forecastlab.stage2 report           # dev results + date-injection test
"""

import json
import random
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from . import canaries, config, forecaster, select, timing
from .budget import BudgetExceeded, Ledger
from .llm import LLMError, OpenRouter, request_body

S1 = config.DATA_DIR / "stage1"
OUT = config.DATA_DIR / "stage2"
SPLIT_FILE = config.ROOT / "eval" / "split_ids.json"
DATE_TEST_N = 50
WORKERS = 4

RUNS = {   # name -> (market_aware, arm, which markets)
    "blind": (False, "A", "dev"),
    "aware": (True, "A", "dev"),
    "dateA2": (False, "A2", "date"),
    "dateB": (False, "B", "date"),
    "dateC": (False, "C", "date"),
}


MULTI = {   # name -> (market_aware, samples drawn). The forecast averages samples s1-s5;
    # blind5 draws s6-s10 too, only to measure the noise of a 5-sample average.
    "blind5": (False, 10),
    "aware5": (True, 5),
}
N_AVG = 5
ABSTAIN_MAJORITY = 3


def aggregate(samples: list[dict]) -> dict:
    """Mean probability and majority abstain over samples s1..s5 (failed samples skipped, never filled in)."""
    used = [x for x in samples[:N_AVG] if x.get("ok")]
    if not used:
        return {"ok": False}
    ps = [x["probability"] for x in used]
    votes = sum(x["abstain"] for x in used)
    return {"ok": True, "probability": statistics.fmean(ps), "n_samples": len(used),
            "sd": statistics.pstdev(ps), "abstain_votes": votes,
            "abstain": votes >= ABSTAIN_MAJORITY if len(used) == N_AVG else votes * 2 > len(used)}


def _jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()] if path.exists() else []


def _log(msg):
    print(msg, flush=True)


def client():
    return OpenRouter(Ledger(OUT / "ledger.jsonl"), OUT / "cache")


# ---------------------------------------------------------------- split

def cmd_split():
    sample = _jsonl(S1 / f"sample_{timing.PRIMARY}.jsonl")
    dev = select.stratified_sample(sample, 100, seed=config.SEED)
    dev_ids = sorted(r["id"] for r in dev)
    test_ids = sorted(r["id"] for r in sample if r["id"] not in set(dev_ids))
    date_ids = sorted(random.Random(config.SEED).sample(dev_ids, DATE_TEST_N))
    split = {"seed": config.SEED, "dev": dev_ids, "test": test_ids, "date_test": date_ids}
    SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    SPLIT_FILE.write_text(json.dumps(split, indent=1) + "\n")
    cats = lambda ids: dict(sorted(__import__("collections").Counter(
        r["category"] for r in sample if r["id"] in set(ids)).items()))
    _log(json.dumps({"dev": len(dev_ids), "test": len(test_ids), "date_test": len(date_ids),
                     "dev_by_category": cats(dev_ids), "test_by_category": cats(test_ids)}, indent=1))


def load_split():
    return json.loads(SPLIT_FILE.read_text())


# ---------------------------------------------------------------- calls

def ask(c: OpenRouter, user: str, valid_ids: set, meta: dict, replicate: str = "") -> dict:
    """One forecast with one retry on a malformed reply. Never fills in a failure."""
    errors = []
    for attempt, tag in enumerate([replicate, replicate + "|retry1"]):
        body = request_body(forecaster.messages(user), forecaster.SCHEMA)
        try:
            r = c.chat(body, replicate=tag, meta={**meta, "attempt": attempt})
        except LLMError as e:
            errors.append(str(e)[:300])
            continue
        try:
            out = forecaster.parse(r["content"], valid_ids)
            return {**out, "ok": True, "attempts": attempt + 1, "cost_usd": r["cost_usd"],
                    "usage": r["usage"], "finish_reason": r.get("finish_reason"), "errors": errors}
        except forecaster.ParseError as e:
            errors.append(f"{e} (finish_reason={r.get('finish_reason')})")
    return {"ok": False, "errors": errors, "attempts": 2}


def cmd_credits():
    d = client().credits()
    _log(f"OpenRouter credit: total {d['total_credits']:.4f}, used {d['total_usage']:.4f}, "
         f"remaining {d['total_credits'] - d['total_usage']:.4f}")


def cmd_probe():
    c = client()
    schema = {"type": "object", "properties": {"current_date_seen": {"type": "string"},
                                               "knowledge_cutoff_seen": {"type": "string"}},
              "required": ["current_date_seen", "knowledge_cutoff_seen"], "additionalProperties": False}
    q = ("Look at your system/developer instructions. Quote exactly the current date and the knowledge "
         "cutoff they state, if any. If none is stated, answer 'none'. Reply with JSON only.")
    out = []
    for i in range(2):
        r = c.chat(request_body([{"role": "user", "content": q}], schema, max_tokens=800),
                   replicate=f"probe{i}", meta={"run": "probe"})
        out.append(r["content"])
        _log(f"probe {i + 1}: {r['content']}  (${r['cost_usd']:.5f}, served by {r['provider']})")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "probe.json").write_text(json.dumps({"replies": out, "asked": q}, indent=1))


def cmd_canary():
    c = client()
    rows, probs = [], {}
    for cid, question, _y, _u in canaries.CANARIES:
        user = (forecaster.date_line(canaries.AS_OF) + "\n\nQuestion: " + question +
                "\n\nNo evidence is available for this question.")
        r = ask(c, user, set(), {"run": "canary", "id": cid})
        rows.append({"id": cid, **r})
        if r["ok"]:
            probs[cid] = r["probability"]
        _log(f"{cid}: {r.get('probability')} {'abstain' if r.get('abstain') else ''} {r.get('errors') or ''}")
    verdict = canaries.evaluate(probs)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "canaries.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    (OUT / "canary_verdict.json").write_text(json.dumps(verdict, indent=1))
    _log(json.dumps(verdict, indent=1))


def cmd_run(name: str, limit: int | None = None):
    if not (OUT / "canary_verdict.json").exists() or \
            json.loads((OUT / "canary_verdict.json").read_text())["verdict"] != "PASS":
        sys.exit("Canaries have not passed; protocol §7.2 forbids running the backtest.")
    market_aware, arm, which = RUNS[name]
    split = load_split()
    ids = split["dev"] if which == "dev" else split["date_test"]
    assert not set(ids) & set(split["test"]), "test markets must not be forecast in Stage 2"
    inputs = {r["market_id"]: r for r in _jsonl(S1 / f"model_inputs_{timing.PRIMARY}.jsonl")}
    out_path = OUT / f"forecasts_{name}.jsonl"
    done = {r["market_id"] for r in _jsonl(out_path) if r.get("ok")}
    todo = [i for i in ids if i not in done][: limit or None]
    run_date = datetime.now(timezone.utc).strftime("%Y-%m-%dT00:00:00Z")
    c = client()

    def one(mid):
        rec = inputs[mid]
        user = forecaster.render(rec, market_aware, arm, run_date_iso=run_date)
        r = ask(c, user, forecaster.evidence_ids(rec), {"run": name, "market_id": mid},
                replicate="A2" if arm == "A2" else "")
        return {"market_id": mid, "run": name, "arm": arm, "market_aware": market_aware,
                "forecast_time": rec["forecast_time"], "stated_date": run_date if arm == "B" else
                (None if arm == "C" else rec["forecast_time"]), **r}

    t0 = time.time()
    with open(out_path, "a") as f, ThreadPoolExecutor(WORKERS) as ex:
        try:
            for i, row in enumerate(ex.map(one, todo)):
                f.write(json.dumps(row, sort_keys=True) + "\n")
                f.flush()
                if (i + 1) % 10 == 0 or i + 1 == len(todo):
                    _log(f"[{name}] {i + 1}/{len(todo)} done, spent ${c.ledger.spent:.4f}, "
                         f"{time.time() - t0:.0f}s")
        except BudgetExceeded as e:
            _log(f"Stopped by the budget cap: {e}")
            sys.exit(3)
    rows = [r for r in _jsonl(out_path) if r["market_id"] in set(ids)]
    _log(f"[{name}] ok {sum(r['ok'] for r in rows)}/{len(ids)}, failures {sum(not r['ok'] for r in rows)}, "
         f"total spent ${c.ledger.spent:.4f}")


def cmd_multi(name: str):
    if json.loads((OUT / "canary_verdict.json").read_text())["verdict"] != "PASS":
        sys.exit("Canaries have not passed; protocol §7.2 forbids running the backtest.")
    market_aware, n = MULTI[name]
    split = load_split()
    ids = split["dev"]
    assert not set(ids) & set(split["test"]), "test markets must not be forecast in Stage 2"
    inputs = {r["market_id"]: r for r in _jsonl(S1 / f"model_inputs_{timing.PRIMARY}.jsonl")}
    forecast_markets(name, ids, market_aware, n, inputs, OUT / f"forecasts_{name}.jsonl")


def forecast_markets(name, ids, market_aware, n, inputs, out_path):
    """n samples per market (prompt v2), aggregated over s1-s5. Resumable; budget-capped."""
    done = {r["market_id"] for r in _jsonl(out_path) if r.get("ok")}
    todo = [i for i in ids if i not in done]
    c = client()

    def one(mid):
        rec = inputs[mid]
        user = forecaster.render(rec, market_aware, "A")
        samples = [ask(c, user, forecaster.evidence_ids(rec), {"run": name, "market_id": mid, "sample": k},
                       replicate=f"{forecaster.PROMPT_VERSION}|s{k}") for k in range(1, n + 1)]
        agg = aggregate(samples)
        extra = {}
        if n >= 2 * N_AVG:
            extra["replicate_avg"] = aggregate(samples[N_AVG:2 * N_AVG])
        return {"market_id": mid, "run": name, "prompt_version": forecaster.PROMPT_VERSION,
                "market_aware": market_aware, "forecast_time": rec["forecast_time"],
                "samples": [{k: x.get(k) for k in ("ok", "probability", "abstain", "rationale", "cited_ids",
                                                     "invalid_cited_ids", "errors")} for x in samples],
                **agg, **extra}

    t0 = time.time()
    with open(out_path, "a") as f, ThreadPoolExecutor(WORKERS) as ex:
        try:
            for i, row in enumerate(ex.map(one, todo)):
                f.write(json.dumps(row, sort_keys=True) + "\n")
                f.flush()
                if (i + 1) % 10 == 0 or i + 1 == len(todo):
                    _log(f"[{name}] {i + 1}/{len(todo)} markets, spent ${c.ledger.spent:.4f}, {time.time() - t0:.0f}s")
        except BudgetExceeded as e:
            _log(f"Stopped by the budget cap: {e}")
            sys.exit(3)
    rows = _jsonl(out_path)
    fails = sum(1 for r in rows for x in r["samples"] if not x["ok"])
    _log(f"[{name}] markets ok {sum(r['ok'] for r in rows)}/{len(ids)}, failed samples {fails}, "
         f"total spent ${c.ledger.spent:.4f}")


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        sys.exit(__doc__)
    cmd = args[0]
    if cmd == "multi":
        cmd_multi(args[1])
    elif cmd == "run":
        cmd_run(args[1], int(args[2]) if len(args) > 2 else None)
    elif cmd == "report":
        from .report2 import cmd_report
        cmd_report()
    else:
        {"split": cmd_split, "credits": cmd_credits, "probe": cmd_probe, "canary": cmd_canary}[cmd]()
