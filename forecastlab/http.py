"""Rate-limited, cached HTTP GET for public read-only APIs.

Responses are cached on disk under data/cache so reruns don't refetch, and a
crawl can resume after interruption. No proxies, no access-restriction
workarounds: if a host refuses us, we stop and report.
"""

import hashlib
import http.client
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from . import config


class FetchError(RuntimeError):
    pass


class RateLimited(FetchError):
    pass


class Client:
    def __init__(self, base_url: str, min_interval_s: float, cache_dir: Path,
                 max_retries: int = 4, backoff_s: float = 10.0,
                 user_agent: str = config.USER_AGENT, retry_body=None, read_cache: bool = True):
        self.read_cache = read_cache    # False for live runs: always fetch fresh, still write the cache
        self.user_agent = user_agent
        self.retry_body = retry_body    # callable(body) -> True if the reply is a "slow down" notice
        self.base_url = base_url.rstrip("/")
        self.min_interval_s = min_interval_s
        self.cache_dir = cache_dir
        self.max_retries = max_retries
        self.backoff_s = backoff_s
        self._last = 0.0
        self.requests_made = 0

    def _cache_path(self, url: str) -> Path:
        h = hashlib.sha256(url.encode()).hexdigest()
        return self.cache_dir / h[:2] / f"{h}.json"

    def url(self, path: str, params: dict | None = None) -> str:
        q = urllib.parse.urlencode({k: v for k, v in (params or {}).items() if v is not None})
        return f"{self.base_url}{path}" + (f"?{q}" if q else "")

    def get_text(self, path: str, params: dict | None = None, use_cache: bool = True) -> str:
        """Plain-text download (e.g. NOAA data files), cached like JSON replies."""
        return self.get_json(path, params, use_cache, parse=False)

    def get_json(self, path: str, params: dict | None = None, use_cache: bool = True, parse: bool = True):
        url = self.url(path, params)
        cp = self._cache_path(url)
        if use_cache and self.read_cache and cp.exists():
            return json.loads(cp.read_text())["body"]
        body = self._fetch(url, parse=parse)
        cp.parent.mkdir(parents=True, exist_ok=True)
        cp.write_text(json.dumps({"url": url, "fetched_at": int(time.time()), "body": body}))
        return body

    def _fetch(self, url: str, parse: bool = True):
        for attempt in range(self.max_retries + 1):
            wait = self.min_interval_s - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            self.requests_made += 1
            req = urllib.request.Request(url, headers={"User-Agent": self.user_agent})
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    text = r.read().decode("utf-8", errors="replace")
            except urllib.error.HTTPError as e:
                if e.code == 429 or e.code >= 500:
                    time.sleep(self.backoff_s * (attempt + 1))
                    continue
                raise FetchError(f"HTTP {e.code} for {url}") from e
            except (urllib.error.URLError, TimeoutError, http.client.HTTPException, ConnectionError) as e:
                time.sleep(self.backoff_s * (attempt + 1))
                continue
            if not parse:
                return text
            try:
                body = json.loads(text)
            except json.JSONDecodeError:
                # GDELT returns plain-text notices (e.g. rate-limit requests) with HTTP 200.
                if "limit requests" in text.lower():
                    time.sleep(self.backoff_s * (attempt + 1))
                    continue
                raise FetchError(f"Non-JSON response for {url}: {text[:200]!r}")
            if self.retry_body and self.retry_body(body):
                time.sleep(self.backoff_s * (attempt + 1))
                continue
            return body
        raise RateLimited(f"Gave up after {self.max_retries + 1} attempts: {url}")


def manifold_client() -> Client:
    return Client(config.MANIFOLD_API, config.MANIFOLD_MIN_INTERVAL_S,
                  config.CACHE_DIR / "manifold")


def gdelt_client() -> Client:
    # Polite: one request per 10 s; on a rate-limit reply wait 5 then 10 minutes,
    # then give up so the crawl stops instead of hammering the server.
    return Client(config.GDELT_DOC_API, config.GDELT_MIN_INTERVAL_S,
                  config.CACHE_DIR / "gdelt", max_retries=2, backoff_s=300.0)


def wikipedia_client() -> Client:
    """MediaWiki Action API. Wikimedia's User-Agent policy requires contact details,
    which come from WIKIMEDIA_CONTACT in .env (never hard-coded or committed)."""
    contact = config.env("WIKIMEDIA_CONTACT")
    if not contact:
        raise SystemExit("Set WIKIMEDIA_CONTACT in .env (an email or URL Wikimedia can reach you at); "
                         "Wikimedia's User-Agent policy requires it.")
    ua = f"forecast-lab/0.1 ({contact}; non-commercial research) python-urllib"
    lagged = lambda b: isinstance(b, dict) and (b.get("error") or {}).get("code") == "maxlag"
    return Client(config.WIKIPEDIA_API, config.WIKIPEDIA_MIN_INTERVAL_S,
                  config.CACHE_DIR / "wikipedia", max_retries=3, backoff_s=30.0,
                  user_agent=ua, retry_body=lagged)


def noaa_client(base_url: str) -> Client:
    # NOAA/NWS data is public domain. The NWS asks clients to "request only the data
    # that you need" and to retry no faster than once a minute when a service is down.
    return Client(base_url, config.NOAA_MIN_INTERVAL_S, config.CACHE_DIR / "noaa",
                  max_retries=2, backoff_s=60.0)
