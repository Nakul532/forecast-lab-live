"""Read-only access to Manifold's public API (docs.manifold.markets/api)."""

from datetime import datetime, timezone

from .http import Client

# Stop paging back once markets were created before this; a market created
# earlier that resolved after the window start is missed (counts are lower bounds).
CREATED_FLOOR_MS = int(datetime(2023, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)


def search_resolved_binary(client: Client, topic_slug: str,
                           created_floor_ms: int = CREATED_FLOOR_MS) -> list[dict]:
    """All resolved binary markets in a topic, newest-created first, down to the floor."""
    out, before = [], None
    while True:
        page = client.get_json("/search-markets", {
            "term": "", "filter": "resolved", "contractType": "BINARY",
            "topicSlug": topic_slug, "sort": "newest", "limit": 1000,
            "beforeTime": before,
        })
        if not page:
            break
        out.extend(page)
        oldest = page[-1]["createdTime"]
        if oldest < created_floor_ms or len(page) < 1000:
            break
        before = oldest
    return [m for m in out if m["createdTime"] >= created_floor_ms]


def get_market(client: Client, market_id: str) -> dict:
    return client.get_json(f"/market/{market_id}")


def get_bets(client: Client, market_id: str) -> list[dict]:
    """Every bet on a market, oldest first."""
    out, before = [], None
    while True:
        page = client.get_json("/bets", {"contractId": market_id, "limit": 1000, "before": before})
        if not page:
            break
        out.extend(page)
        if len(page) < 1000:
            break
        before = page[-1]["id"]
    out.sort(key=lambda b: b["createdTime"])
    return out
