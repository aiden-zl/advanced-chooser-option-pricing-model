"""Massive (formerly Polygon.io) connection: listed JPM option contracts and daily bars.

Week 4 uses ordinary exchange-traded JPM calls and puts only to read the market's
implied volatility. No chooser option is exchange-traded, so none is downloaded.

Free tier, verified 2026-12-17:
* about 2 years of history (a 2023 contract returns NOT_AUTHORIZED, 2025 works);
* 5 requests per minute, so calls are spaced 12.5 s apart;
* daily bars are trades (open/high/low/close/volume/number of trades), not quotes.

Every response is cached in data/cache/massive/ (gitignored), so a re-run only fetches
what is missing and an interrupted pull resumes where it stopped. The raw bars are
not committed: the repo is public and the free tier is for personal use, so only
derived tables (implied volatilities, benchmark prices, errors) are committed.

Run directly to test the connection:  python -m src.data_sources.massive
"""

from __future__ import annotations

import json
import time

import requests

from .config import CACHE_DIR, require_key

BASE = "https://api.massive.com"
CACHE = CACHE_DIR / "massive"
_PACE = 12.5  # seconds between live calls (5 per minute)
_last_call = 0.0


def _get(url: str, params: dict | None = None) -> dict:
    """One paced GET with retries on rate limits and network errors."""
    global _last_call
    params = dict(params or {}, apiKey=require_key("MASSIVE_API_KEY"))
    for attempt in range(6):
        wait = _PACE - (time.monotonic() - _last_call)
        if wait > 0:
            time.sleep(wait)
        _last_call = time.monotonic()
        try:
            r = requests.get(url, params=params, timeout=60)
        except requests.RequestException:
            time.sleep(30)
            continue
        if r.status_code == 429:
            time.sleep(60)
            continue
        data = r.json()
        if data.get("status") == "NOT_AUTHORIZED":
            raise PermissionError(data.get("message"))
        return data
    raise RuntimeError(f"Massive: no valid response for {url}")


def _cached(name: str, fetch) -> dict | list:
    path = CACHE / f"{name}.json"
    if path.exists():
        return json.loads(path.read_text())
    data = fetch()
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return data


def list_contracts(underlying: str, exp_from: str, exp_to: str, expired: bool) -> list[dict]:
    """All listed contracts on `underlying` expiring in [exp_from, exp_to]."""
    def fetch():
        rows, url = [], f"{BASE}/v3/reference/options/contracts"
        params = {"underlying_ticker": underlying, "expired": str(expired).lower(),
                  "expiration_date.gte": exp_from, "expiration_date.lte": exp_to, "limit": 1000}
        while url:
            d = _get(url, params)
            rows += d.get("results", [])
            url, params = d.get("next_url"), None  # next_url carries the cursor
        return rows
    return _cached(f"contracts_{underlying}_{exp_from}_{exp_to}_{'expired' if expired else 'active'}", fetch)


def daily_bars(ticker: str, start: str, end: str) -> list[dict]:
    """Daily trade bars for one option contract. Empty list if it never traded."""
    def fetch():
        d = _get(f"{BASE}/v2/aggs/ticker/{ticker}/range/1/day/{start}/{end}",
                 {"adjusted": "true", "sort": "asc", "limit": 50000})
        return d.get("results", [])
    return _cached(f"bars_{ticker.replace(':', '_')}_{start}_{end}", fetch)


def cached_bars(ticker: str, start: str, end: str) -> list[dict] | None:
    """Bars from the local cache only (None if not downloaded yet). Never calls the API."""
    path = CACHE / f"bars_{ticker.replace(':', '_')}_{start}_{end}.json"
    return json.loads(path.read_text()) if path.exists() else None


def check_connection() -> None:
    bars = daily_bars("O:JPM250516C00230000", "2025-01-01", "2025-05-16")
    print(f"[massive] OK  {len(bars)} daily bars for the JPM May-2025 $230 call")


if __name__ == "__main__":
    check_connection()
