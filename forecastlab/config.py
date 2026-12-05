"""Fixed protocol settings for the Stage 1 harness. See docs/protocol.md."""

from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"          # git-ignored: Manifold data may not be redistributed
CACHE_DIR = DATA_DIR / "cache"

# Backtest window: only markets resolved after the gpt-oss release date.
MODEL_RELEASE = datetime(2025, 8, 5, tzinfo=timezone.utc)
MODEL_RELEASE_MS = int(MODEL_RELEASE.timestamp() * 1000)

# The forecast time t must be after the model's knowledge cutoff (June 2024),
# otherwise the model's own training data contains news from after t.
# Stricter option (same buffer as the resolution window): t >= MODEL_RELEASE.
KNOWLEDGE_CUTOFF_END = datetime(2024, 7, 1, tzinfo=timezone.utc)
T_MIN_MS = int(KNOWLEDGE_CUTOFF_END.timestamp() * 1000)

HORIZON_DAYS = 7
HORIZON_MS = HORIZON_DAYS * 24 * 3600 * 1000
EVIDENCE_WINDOW_DAYS = 30
# GDELT returns items up to ~20 h past enddatetime, so the query window ends a day before t.
# The seen < t gate still applies to every item.
GDELT_END_BUFFER_HOURS = 24

SAMPLE_SIZE = 400
SEED = 20251105

# Pre-filter on final counts (cheap); the real activity filter uses bets before t.
MIN_FINAL_BETTORS = 20
MIN_FINAL_VOLUME = 1000
MIN_BETTORS_BEFORE_T = 10

# Topic slug -> category label (checked live via GET /v0/group/[slug]).
# Order matters: a market tagged with several topics gets the first match.
TOPICS = {
    "economics-default": "economics",
    "macroeconomics": "economics",
    "economy": "economics",
    "finance": "finance",
    "weather": "weather",
    "entertainment": "entertainment",
    "science-default": "science",
    "ai": "tech",
    "technology-default": "tech",
}

# Any market carrying one of these tags is excluded (neutrality / sensitivity).
EXCLUDED_SLUGS = {
    "politics-default", "us-politics", "elections", "world-elections",
    "us-elections", "geopolitics", "trump", "israel", "ukraine", "russia",
    "middle-east", "war", "wars", "terrorism", "crime", "death", "deaths",
}

# Question-text filter for sensitive or political topics the tags miss.
# Regexes matched case-insensitively against the question; \b marks word edges.
EXCLUDED_KEYWORDS = [
    r"\belect", r"\bpresident", r"\bsenat", r"\bcongress", r"\bparliament",
    r"\bprime minister", r"\btrump", r"\bbiden", r"\bharris\b", r"\bvance\b",
    r"\bdemocrat", r"\brepublican", r"\bgop\b", r"\bputin", r"\bzelensk",
    r"\bnetanyahu", r"\bwars?\b", r"\binvad", r"\binvasion", r"\bceasefire",
    r"\bmissile", r"\bnuclear (strike|weapon|war)", r"\bmilitar",
    r"\bdie[sd]?\b", r"\bdeath", r"\bdead\b", r"\bkill", r"\bmurder",
    r"\bshooting", r"\bassassin", r"\bterror", r"\battack", r"\bhostage",
    r"\bsuicide", r"\btragedy", r"\bplane crash", r"\bcasualt", r"\bimpeach",
    r"\bindict", r"\barrest", r"\bpardon", r"\bsupreme court", r"\btariff",
]

USER_AGENT = "forecast-lab/0.1 (non-commercial research; public API only)"

MANIFOLD_API = "https://api.manifold.markets/v0"
MANIFOLD_MIN_INTERVAL_S = 0.2     # 5 req/s, well under 500/min
GDELT_DOC_API = "https://api.gdeltproject.org/api/v2/doc/doc"
GDELT_MIN_INTERVAL_S = 10.0       # GDELT asks for at most one request per 5 s; we use 10
WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"
WIKIPEDIA_MIN_INTERVAL_S = 1.0    # serial requests, 1/s, plus maxlag=5 on every call
WIKI_MAX_ARTICLES = 2             # articles per market
WIKI_SEARCH_LIMIT = 5             # search candidates tried per market
WIKI_MAX_CHARS = 1500             # lead-section text per article shown to the model


def env(key: str) -> str | None:
    """Read KEY from the process environment or the git-ignored .env file."""
    import os
    if os.environ.get(key):
        return os.environ[key]
    path = ROOT / ".env"
    if path.exists():
        for line in path.read_text().splitlines():
            k, sep, v = line.partition("=")
            if sep and k.strip() == key:
                return v.strip().strip('"').strip("'") or None
    return None

NOAA_MIN_INTERVAL_S = 2.0
NHC_HURDAT2_URL = "https://www.nhc.noaa.gov/data/hurdat"
HURDAT2_ATLANTIC_FILE = "/hurdat2-1851-2025-092326.txt"   # seasons through 2025
SPC_REPORTS_URL = "https://www.spc.noaa.gov/climo/reports"
CLIMATOLOGY_SEASONS = 30
