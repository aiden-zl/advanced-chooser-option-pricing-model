"""Week 4 data pull: market inputs for 2023-2026 and listed JPM option prices.

Week 4 builds a synthetic chooser benchmark from real data. The listed-option source
(Massive free tier) only reaches back about two years, so the evaluation window is
18 Dec 2024 to 16 Dec 2026, and the Week 2 dataset (2018-2024) is left untouched.

Steps (each one is cached or skips files that already exist, so the script resumes):
1. market   - Yahoo JPM and VIX daily bars, FRED Treasury yields, GDELT news tone
              -> data/raw/week4/ (committed, like Weeks 1-2)
2. contracts- list of listed JPM option contracts (Massive reference data)
3. select   - only the contracts the benchmark needs: expiries either side of 6 and
              12 months, strikes around the chooser strike and at the money
              -> data/raw/week4/option_contracts_selected.csv (committed: tickers only)
4. bars     - daily trade bars for every selected contract -> data/cache/massive/
              (gitignored; see src/data_sources/massive.py)

Usage:  python -m src.pull_week4            # all steps (option bars take ~2-3 hours)
        python -m src.pull_week4 --plan     # steps 1-3 only, print how many contracts
        python -m src.pull_week4 --bars     # reproduce: bars for the committed contract list only
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .data_sources import fred, gdelt, massive, yahoo
from .data_sources.config import RAW_DIR

OUT = RAW_DIR / "week4"
EVAL_START, EVAL_END = "2024-12-18", "2026-12-16"   # option data window (free tier: ~2 years)
MARKET_START = "2023-01-01"                          # one extra year so 252-day volatility exists
RATES = ["DTB3", "DGS6MO", "DGS1"]

# Chooser contract used for the benchmark (same shape as the paper's)
MONEYNESS = 150.0 / 156.70      # paper: K / S0 = 0.957, so the call starts slightly in the money
TARGET_TENORS = (0.5, 1.0)      # T1 and T2 in years
STRIKE_BAND = (0.93, 1.02)      # strikes pulled, as a fraction of spot: K* ~ 0.95, K ~ 0.96, at the money 1.00
PUT_MAX, CALL_MIN = 1.02, 0.97  # puts up to 1.02 x spot, calls from 0.97 x spot (both near the money)
MIN_DAYS = 30                   # ignore expiries closer than this (prices dominated by noise)


def pull_market() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for t in ("JPM", "^VIX"):
        p = OUT / yahoo.file_name(t)
        if not p.exists():
            yahoo.fetch_daily(t, MARKET_START, EVAL_END).to_csv(p)
    p = OUT / "fred_daily.csv"
    if not p.exists():
        pd.concat({s: fred.fetch_series(s, MARKET_START, EVAL_END) for s in RATES}, axis=1) \
            .rename_axis("date").to_csv(p)
    p = OUT / "gdelt_jpm_tone_daily.csv"
    if not p.exists():
        tone = gdelt._to_series(gdelt._get("timelinetone", "2024-06-01", EVAL_END, cache_name="timelinetone_week4"), "tone")
        vol = gdelt._to_series(gdelt._get("timelinevolraw", "2024-06-01", EVAL_END, cache_name="timelinevolraw_week4"),
                               "articles")
        pd.concat([tone, vol], axis=1).to_csv(p)


def all_contracts() -> pd.DataFrame:
    rows = []
    for expired in (True, False):
        rows += massive.list_contracts("JPM", "2025-01-01", "2029-12-31", expired)
    df = pd.DataFrame(rows).drop_duplicates("ticker")
    df["expiration_date"] = pd.to_datetime(df.expiration_date)
    return df[df.underlying_ticker == "JPM"]


def is_monthly(d: pd.Timestamp) -> bool:
    """Standard monthly expiry: third Friday (Thursday when that Friday is a holiday)."""
    return 15 <= d.day <= 21 and d.day_of_week in (3, 4)


def select_contracts(contracts: pd.DataFrame, spot: pd.Series) -> pd.DataFrame:
    """Contracts the benchmark needs on at least one valuation date.

    On each date, for each target tenor (6 and 12 months), take the monthly expiry just
    before and just after it, and every listed strike between 0.93 and 1.02 x spot plus
    one strike beyond each end (so the chooser strike is always bracketed). Puts and calls
    are both kept: puts below spot are the liquid side for K and K*, and having both at
    the same strike lets me check put-call parity.
    """
    con = contracts[contracts.expiration_date.map(is_monthly)]
    exps = np.sort(con.expiration_date.unique())
    con = con[con.strike_price % 5 == 0]  # $5 grid only: the $2.50 strikes double the pull for little gain
    strikes = {e: np.sort(g.strike_price.unique()) for e, g in con.groupby("expiration_date")}
    need: set[tuple] = set()
    for t, s in spot.loc[EVAL_START:EVAL_END].items():
        tau = (exps - np.datetime64(t)) / np.timedelta64(365, "D")
        ok = tau * 365 >= MIN_DAYS
        for T in TARGET_TENORS:
            lo = exps[ok & (tau <= T)]
            hi = exps[ok & (tau > T)]
            for e in ([lo.max()] if len(lo) else []) + ([hi.min()] if len(hi) else []):
                k = strikes[pd.Timestamp(e)]
                i0 = max(np.searchsorted(k, STRIKE_BAND[0] * s) - 1, 0)
                i1 = min(np.searchsorted(k, STRIKE_BAND[1] * s, side="right") + 1, len(k))
                for x in k[i0:i1]:
                    if x <= PUT_MAX * s:
                        need.add((pd.Timestamp(e), float(x), "put"))
                    if x >= CALL_MIN * s:
                        need.add((pd.Timestamp(e), float(x), "call"))
    key = pd.MultiIndex.from_tuples(sorted(need), names=["expiration_date", "strike_price", "contract_type"])
    sel = con.set_index(["expiration_date", "strike_price", "contract_type"])
    sel = sel[sel.index.isin(key)].reset_index()
    return sel[["ticker", "contract_type", "expiration_date", "strike_price", "exercise_style"]] \
        .sort_values(["expiration_date", "strike_price", "contract_type"]).reset_index(drop=True)


def fill_contracts(contracts: pd.DataFrame, spot: pd.Series, missing: list, stress: tuple) -> pd.DataFrame:
    """Second pass for days with no benchmark (long-dated options that did not trade).

    For each missing day, take every monthly expiry within reach of each target tenor
    (6 months: 0.15-1.1 years; 12 months: 0.65-1.6 years) and only the strikes that day
    needs: within $5 of K = 0.957 S, of K* (about 0.947 S) and of the stock price. Days in
    the April 2025 sell-off come first, so the high-volatility test is covered even if the
    pull stops early.
    """
    con = contracts[contracts.expiration_date.map(is_monthly) & (contracts.strike_price % 5 == 0)]
    order = sorted(missing, key=lambda d: (not (stress[0] <= d <= stress[1]), d))
    rows, seen = [], set()
    for d in order:
        s = spot[d]
        tau = (con.expiration_date - d).dt.days / 365
        near = lambda k: (con.strike_price - k).abs() <= 5
        for lo, hi in ((0.15, 1.1), (0.65, 1.6)):
            c = con[tau.between(lo, hi) & (near(MONEYNESS * s) | near(0.947 * s) | near(s))]
            c = c[np.where(c.contract_type == "put", c.strike_price <= PUT_MAX * s, c.strike_price >= CALL_MIN * s)]
            for r in c.itertuples():
                if r.ticker not in seen:
                    seen.add(r.ticker)
                    rows.append(r)
    out = pd.DataFrame(rows).drop(columns="Index", errors="ignore")
    return out[["ticker", "contract_type", "expiration_date", "strike_price", "exercise_style"]]


def pull_bars(sel: pd.DataFrame) -> None:
    n = len(sel)
    for i, row in enumerate(sel.itertuples(), 1):
        end = min(row.expiration_date, pd.Timestamp(EVAL_END)).strftime("%Y-%m-%d")
        massive.daily_bars(row.ticker, EVAL_START, end)
        if i % 25 == 0 or i == n:
            print(f"  bars {i}/{n}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Week 4 data pull")
    ap.add_argument("--plan", action="store_true", help="stop before downloading option bars")
    ap.add_argument("--fill", action="store_true", help="second pass for days without a benchmark")
    ap.add_argument("--bars", action="store_true",
                    help="download bars for the committed option_contracts_selected.csv (exact reproduction)")
    args = ap.parse_args()
    pull_market()
    if args.bars:
        pull_bars(pd.read_csv(OUT / "option_contracts_selected.csv", parse_dates=["expiration_date"]))
        return
    spot = pd.read_csv(OUT / "yahoo_jpm_daily.csv", index_col="date", parse_dates=True).close
    if args.fill:
        bm = pd.read_csv(RAW_DIR.parent / "processed" / "week4" / "benchmark_daily.csv", index_col="date",
                         parse_dates=True)
        cal = spot.loc[EVAL_START:EVAL_END].index
        missing = [d for d in cal if d not in bm.index or pd.isna(bm.loc[d, "main_benchmark"])]
        base = pd.read_csv(OUT / "option_contracts_selected.csv", parse_dates=["expiration_date"])
        extra = fill_contracts(all_contracts(), spot, missing, (pd.Timestamp("2025-04-02"), pd.Timestamp("2025-05-30")))
        extra = extra[~extra.ticker.isin(base.ticker)]
        print(f"Fill pass: {len(missing)} days without a benchmark, {len(extra)} extra contracts "
              f"(about {len(extra) * massive._PACE / 3600:.1f} h)", flush=True)
        pd.concat([base, extra]).to_csv(OUT / "option_contracts_selected.csv", index=False)
        if not args.plan:
            pull_bars(extra)
        return
    sel = select_contracts(all_contracts(), spot)
    sel.to_csv(OUT / "option_contracts_selected.csv", index=False)
    print(f"Selected {len(sel)} contracts on {sel.expiration_date.nunique()} expiries "
          f"({(sel.contract_type == 'call').sum()} calls, {(sel.contract_type == 'put').sum()} puts); "
          f"about {len(sel) * massive._PACE / 3600:.1f} h at the free-tier pace")
    if not args.plan:
        pull_bars(sel)


if __name__ == "__main__":
    main()
