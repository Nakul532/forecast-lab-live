"""Point-in-time category base rate.

For a market forecast at t, the base rate is the YES share among reference
markets in the same category that had already RESOLVED BEFORE t, with
Laplace smoothing: (yes + 1) / (n + 2). It uses only outcomes knowable at t.

The reference set is every resolved YES/NO binary market found in the topic
searches that passes the activity pre-filter (20+ traders, 1,000+ mana),
including markets resolved before the backtest window. Tag/keyword exclusions
are not applied to the reference set (that would need a full fetch per market).
If a category has fewer than MIN_REF prior resolutions, all categories are pooled.
"""

import bisect
from collections import defaultdict

MIN_REF = 20


class BaseRate:
    def __init__(self, reference: list[dict]):
        """reference rows: {"category", "resolution_ms", "y"}"""
        self._by_cat = defaultdict(list)
        self._all = []
        for r in sorted(reference, key=lambda r: r["resolution_ms"]):
            self._by_cat[r["category"]].append(r)
            self._all.append(r)
        self._times = {c: [r["resolution_ms"] for r in rows] for c, rows in self._by_cat.items()}
        self._cum = {c: _cumsum(rows) for c, rows in self._by_cat.items()}
        self._all_times = [r["resolution_ms"] for r in self._all]
        self._all_cum = _cumsum(self._all)

    def at(self, category: str, t_ms: int) -> tuple[float, int, str]:
        """(rate, n_reference, scope) using only markets resolved strictly before t."""
        times = self._times.get(category, [])
        n = bisect.bisect_left(times, t_ms)
        if n >= MIN_REF:
            return (self._cum[category][n] + 1) / (n + 2), n, "category"
        n = bisect.bisect_left(self._all_times, t_ms)
        return (self._all_cum[n] + 1) / (n + 2), n, "all"


def _cumsum(rows):
    out = [0]
    for r in rows:
        out.append(out[-1] + r["y"])
    return out
