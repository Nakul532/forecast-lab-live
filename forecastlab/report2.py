"""Stage 2 dev report: scores vs baselines, abstention, breakdowns, date-injection test.
Writes data/stage2/dev_report.json and eval/stage2_dev.md. See docs/protocol.md §7.4-7.6.
"""

import json
import math
import random
import statistics
from collections import defaultdict

from . import config, timing

S1 = config.DATA_DIR / "stage1"
OUT = config.DATA_DIR / "stage2"
EPS = 1e-6
BOOT = 10_000
SMALL = 10


def _jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []


def brier(ps, ys):
    return statistics.fmean((p - y) ** 2 for p, y in zip(ps, ys))


def logloss(ps, ys):
    return statistics.fmean(-(y * math.log(max(p, EPS)) + (1 - y) * math.log(max(1 - p, EPS))) for p, y in zip(ps, ys))


def logit(p):
    p = min(max(p, EPS), 1 - EPS)
    return math.log(p / (1 - p))


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def ece(ps, ys, bins=10):
    tot, n = 0.0, len(ps)
    for b in range(bins):
        idx = [i for i, p in enumerate(ps) if (b / bins <= p < (b + 1) / bins) or (b == bins - 1 and p == 1)]
        if idx:
            tot += len(idx) / n * abs(statistics.fmean(ps[i] for i in idx) - statistics.fmean(ys[i] for i in idx))
    return tot


def boot_ci(diffs, seed=config.SEED):
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(statistics.fmean(diffs[rng.randrange(n)] for _ in range(n)) for _ in range(BOOT))
    return [round(means[int(0.025 * BOOT)], 4), round(means[int(0.975 * BOOT) - 1], 4)]


def pool(ai, mk, w):
    return sigmoid(w * logit(ai) + (1 - w) * logit(mk))


def fit_pool_weight(rows):
    grid = [i / 100 for i in range(101)]
    return min(grid, key=lambda w: logloss([pool(r["ai"], r["market"], w) for r in rows], [r["y"] for r in rows]))


def score_block(rows, with_pool_w=None):
    """rows: dicts with ai, market, base, y."""
    if not rows:
        return {"n": 0}
    ys = [r["y"] for r in rows]
    out = {"n": len(rows), "yes_rate": round(statistics.fmean(ys), 3)}
    series = {"ai": [r["ai"] for r in rows], "market": [r["market"] for r in rows],
              "base_rate": [r["base"] for r in rows], "fifty": [0.5] * len(rows)}
    if with_pool_w is not None:
        series["pool"] = [pool(r["ai"], r["market"], with_pool_w) for r in rows]
    for k, ps in series.items():
        out[f"brier_{k}"] = round(brier(ps, ys), 4)
        out[f"logloss_{k}"] = round(logloss(ps, ys), 4)
    out["skill_ai_vs_market"] = round(1 - out["brier_ai"] / out["brier_market"], 3) if out["brier_market"] else None
    out["skill_ai_vs_base_rate"] = round(1 - out["brier_ai"] / out["brier_base_rate"], 3)
    out["ece_ai"] = round(ece(series["ai"], ys), 3)
    out["ece_market"] = round(ece(series["market"], ys), 3)
    if len(rows) >= SMALL:
        d = [(a - y) ** 2 - (m - y) ** 2 for a, m, y in zip(series["ai"], series["market"], ys)]
        out["brier_ai_minus_market_ci95"] = boot_ci(d)
    else:
        out["too_small"] = True
    return out


def evidence_labels():
    outcomes = {o["market_id"]: o for o in _jsonl(S1 / f"outcomes_{timing.PRIMARY}.jsonl")}
    wiki = {r["market_id"]: r for r in _jsonl(S1 / f"wiki_{timing.PRIMARY}.jsonl")}
    for mid, o in outcomes.items():
        items = wiki.get(mid, {}).get("items", [])
        o["wiki_found"] = ("title" if any(i.get("found_by") == "title" for i in items)
                           else "search_only" if items else "none")
        o["news"] = "has_news" if o["has_news"] else "no_news"
    return outcomes


def run_rows(name, outcomes):
    rows = []
    for f in _jsonl(OUT / f"forecasts_{name}.jsonl"):
        if not f.get("ok"):
            continue
        o = outcomes[f["market_id"]]
        rows.append({"market_id": f["market_id"], "ai": f["probability"], "abstain": f["abstain"],
                     "market": o["market_prob_at_t"], "base": o["base_rate_at_t"], "y": o["y"],
                     "category": o["category"], "evidence_type": o["evidence_type"],
                     "news": o["news"], "wiki_found": o["wiki_found"],
                     "cited": len(f["cited_ids"]), "invalid_cited": len(f["invalid_cited_ids"])})
    return rows


def breakdowns(rows, w):
    out = {}
    for key in ("category", "evidence_type", "news", "wiki_found"):
        groups = defaultdict(list)
        for r in rows:
            groups[r[key]].append(r)
        out[key] = {g: {"all": score_block(v, w),
                        "answered_only": score_block([r for r in v if not r["abstain"]], w),
                        "abstention_rate": round(statistics.fmean(r["abstain"] for r in v), 3)}
                    for g, v in sorted(groups.items())}
    return out


def version_report(rows, w):
    answered = [r for r in rows if not r["abstain"]]
    return {
        "n": len(rows), "abstention_rate": round(statistics.fmean(r["abstain"] for r in rows), 3),
        "coverage_answered": len(answered),
        "all": score_block(rows, w), "answered_only": score_block(answered, w),
        "invalid_cited_ids": sum(r["invalid_cited"] for r in rows),
        "share_citing_evidence": round(statistics.fmean(r["cited"] > 0 for r in rows), 3),
        "breakdowns": breakdowns(rows, w),
    }


def date_test(outcomes):
    arms = {"A": {r["market_id"]: r for r in run_rows("blind", outcomes)}}
    for a, n in (("A2", "dateA2"), ("B", "dateB"), ("C", "dateC")):
        arms[a] = {r["market_id"]: r for r in run_rows(n, outcomes)}
    ids = sorted(set.intersection(*(set(v) for v in arms.values())))
    p = {a: [arms[a][i]["ai"] for i in ids] for a in arms}
    ys = [arms["A"][i]["y"] for i in ids]
    absdiff = lambda a: [abs(x - y) for x, y in zip(p[a], p["A"])]
    noise = absdiff("A2")
    res = {"n": len(ids), "brier": {a: round(brier(p[a], ys), 4) for a in p},
           "mean_prob": {a: round(statistics.fmean(p[a]), 4) for a in p},
           "abstention_rate": {a: round(statistics.fmean(arms[a][i]["abstain"] for i in ids), 3) for a in p},
           "mean_abs_diff_vs_A": {a: round(statistics.fmean(absdiff(a)), 4) for a in ("A2", "B", "C")}}
    verdict = {}
    for a in ("B", "C"):
        excess = [d - n for d, n in zip(absdiff(a), noise)]
        signed = [x - y for x, y in zip(p[a], p["A"])]
        ci_ex, ci_s = boot_ci(excess), boot_ci(signed)
        shifts = ci_ex[0] > 0 or ci_s[0] > 0 or ci_s[1] < 0
        verdict[a] = {"excess_abs_diff_over_noise": round(statistics.fmean(excess), 4), "excess_ci95": ci_ex,
                      "mean_signed_shift": round(statistics.fmean(signed), 4), "signed_ci95": ci_s,
                      "verdict": "stated date SHIFTS answers" if shifts else "no detectable shift"}
    res["tests"] = verdict
    return res


def cmd_report():
    outcomes = evidence_labels()
    split = json.loads((config.ROOT / "eval" / "split_ids.json").read_text())
    blind = [r for r in run_rows("blind", outcomes) if r["market_id"] in set(split["dev"])]
    aware = [r for r in run_rows("aware", outcomes) if r["market_id"] in set(split["dev"])]
    w = fit_pool_weight(blind)
    rep = {
        "caveat": "Manifold is play money (mana): beating its prices is easier than beating a real-money market.",
        "dev_markets": len(split["dev"]),
        "pool_weight_on_ai_fitted_on_dev": w,
        "market_blind": version_report(blind, w),
        "market_aware": version_report(aware, None),
        "date_injection_test": date_test(outcomes),
        "canaries": json.loads((OUT / "canary_verdict.json").read_text()),
        "probe": json.loads((OUT / "probe.json").read_text())["replies"],
        "spend_usd_ledger": round(sum(r["cost_usd"] for r in _jsonl(OUT / "ledger.jsonl")), 4),
    }
    (OUT / "dev_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
