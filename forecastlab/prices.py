"""Market price at time t, rebuilt from bets (Manifold has no price-history endpoint)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PriceSnapshot:
    prob: float | None          # MARKET: probAfter of the last bet strictly before t
    last_bet_ms: int | None
    bets_before_t: int
    bettors_before_t: int


def snapshot(bets: list[dict], t_ms: int) -> PriceSnapshot:
    """Use only bets created strictly before t."""
    before = [b for b in bets
              if b["createdTime"] < t_ms and not b.get("isRedemption")
              and b.get("probAfter") is not None]
    if not before:
        return PriceSnapshot(None, None, 0, 0)
    last = max(before, key=lambda b: b["createdTime"])
    traders = {b["userId"] for b in before if (b.get("amount") or 0) != 0}
    return PriceSnapshot(float(last["probAfter"]), last["createdTime"], len(before), len(traders))
