"""Candidate filtering and stratified sampling. See docs/protocol.md §2."""

import random
import re
from collections import defaultdict

from . import config

_EXCLUDED_RE = re.compile("|".join(config.EXCLUDED_KEYWORDS), re.IGNORECASE)


def category_of(group_slugs: list[str]) -> str | None:
    s = set(group_slugs or [])
    for slug, cat in config.TOPICS.items():
        if slug in s:
            return cat
    return None


def exclusion_reason(m: dict) -> str | None:
    """Why a full market object is ineligible, or None if it passes the static filters.

    These filters use only fields fixed before t (question, tags, type) plus the
    resolution window and final activity pre-filter. The resolution fields are
    used here for eligibility only and are never passed to the model.
    """
    if m.get("outcomeType") != "BINARY":
        return "not binary"
    if m.get("token", "MANA") != "MANA":
        return "not a mana market"
    if m.get("resolution") not in ("YES", "NO"):
        return "resolution not YES/NO"
    if (m.get("resolutionTime") or 0) <= config.MODEL_RELEASE_MS:
        return "resolved before window start"
    if set(m.get("groupSlugs") or []) & config.EXCLUDED_SLUGS:
        return "excluded tag"
    if _EXCLUDED_RE.search(m.get("question") or ""):
        return "excluded keyword"
    if category_of(m.get("groupSlugs")) is None:
        return "no category"
    if (m.get("uniqueBettorCount") or 0) < config.MIN_FINAL_BETTORS:
        return "too few bettors (final)"
    if (m.get("volume") or 0) < config.MIN_FINAL_VOLUME:
        return "too little volume (final)"
    return None


def stratified_sample(rows: list[dict], n: int, seed: int = config.SEED) -> list[dict]:
    """Proportional allocation by category (largest remainder), deterministic."""
    rows = sorted(rows, key=lambda r: r["id"])
    if len(rows) <= n:
        return rows
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    total = len(rows)
    quotas = {c: n * len(v) / total for c, v in by_cat.items()}
    alloc = {c: int(q) for c, q in quotas.items()}
    for c in sorted(quotas, key=lambda c: (-(quotas[c] - alloc[c]), c))[: n - sum(alloc.values())]:
        alloc[c] += 1
    rng = random.Random(seed)
    out = []
    for c in sorted(by_cat):
        out.extend(rng.sample(by_cat[c], alloc[c]))
    return sorted(out, key=lambda r: r["id"])
