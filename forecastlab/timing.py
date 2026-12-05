"""Forecast-time rules. See docs/protocol.md §3.

Manifold's API defines closeTime as "Min of creator's chosen date, and
resolutionTime" and keeps no edit history. So when a market resolved early,
its original scheduled close is overwritten and cannot be recovered.

Rule CREATED (primary):
    t = market creation + 14 days, keeping only markets still open at t
    (closeTime > t; closeTime is capped at resolutionTime, so this also means
    not yet resolved). Creation time and "open at t" are both knowable at t,
    so t carries no outcome or resolution-timing information. The only
    future-dependent selections are the study-wide ones: resolved YES/NO
    after the window start, and resolved by the fetch date.

Rule SCHEDULED (comparison, Nakul's earlier rule):
    t = scheduled close - 7 days, only where the scheduled close is still
    visible (closeTime < resolutionTime, i.e. the market reached its own
    close date before being resolved). Markets that resolved before t are
    dropped. Markets whose closeTime was overwritten by an early resolution
    are excluded, because their scheduled close is unknown.

Rule MIN (comparison only):
    t = min(close, resolution) - 7 days. Because this ties t to when the
    answer became known, it leaks timing information; it is computed only
    to report how much the choice matters.
"""

from dataclasses import dataclass

from . import config

CREATED = "created"
SCHEDULED = "scheduled"
MIN = "min"
RULES = (CREATED, SCHEDULED, MIN)
PRIMARY = CREATED
CREATED_OFFSET_MS = 14 * 24 * 3600 * 1000


@dataclass(frozen=True)
class Timing:
    t_ms: int | None
    reason: str          # "ok" or why the market is excluded under this rule


def scheduled_close_visible(m: dict) -> bool:
    close, res = m.get("closeTime"), m.get("resolutionTime")
    return close is not None and res is not None and close < res


def forecast_time(m: dict, rule: str) -> Timing:
    close, res = m.get("closeTime"), m.get("resolutionTime")
    if close is None or res is None:
        return Timing(None, "missing close or resolution time")
    if rule == CREATED:
        t = m["createdTime"] + CREATED_OFFSET_MS
        if close <= t:
            return Timing(None, "closed or resolved before t")
        return _after_cutoff(t)
    if rule == SCHEDULED:
        if not scheduled_close_visible(m):
            return Timing(None, "scheduled close overwritten by early resolution")
        t = close - config.HORIZON_MS
    elif rule == MIN:
        t = min(close, res) - config.HORIZON_MS
    else:
        raise ValueError(rule)
    if res <= t:
        return Timing(None, "resolved before t")
    if t <= m["createdTime"]:
        return Timing(None, "market created after t")
    return _after_cutoff(t)


def _after_cutoff(t: int) -> Timing:
    if t < config.T_MIN_MS:
        return Timing(None, "t before model knowledge cutoff")
    return Timing(t, "ok")
