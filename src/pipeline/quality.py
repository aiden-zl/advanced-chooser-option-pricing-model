"""Week 2 addendum: data-quality rules and feature-stability checks.

Reads the finished Week 2 dataset (data/processed/features_daily.parquet) and never
changes it. Writes to data/processed/quality/:

* quality_report.json  - every data-quality rule with pass/fail and details
* feature_stability.csv - drift of each feature across the planned Week 5 split

Data quality: declarative rules on the dataset (schema, calendar, completeness, ranges,
staleness, internal consistency), so a bad upstream file fails loudly instead of
silently changing a model input.

Feature stability: the Week 5 models will train on the first 70% of days, tune on the
next 15% and test on the last 15% (time-ordered). A feature whose distribution in the
later periods looks nothing like training is risky to learn from. I measure that with
the Population Stability Index (PSI) on the training deciles and a two-sample
Kolmogorov-Smirnov test.

Usage:  python -m src.pipeline.quality            # run and write outputs
        python -m src.pipeline.quality --check    # run only
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy import stats

from ..data_sources.config import RAW_DIR, ROOT
from .features import FEATURES
from .run import RANGES

PROC = ROOT / "data" / "processed"
OUT = PROC / "quality"
SPLIT = (0.70, 0.15, 0.15)

# Longest run of identical consecutive values that is normal for each daily-updated
# feature, in trading days. A longer run means the source stopped updating. Features built
# from dividends, monthly macro releases or the policy rate are left out: their values can
# legitimately repeat for months (the trailing dividend sat at $4.00 from July 2022 to October 2023),
# so for dividends I check the payment dates instead.
MAX_FLAT = {
    "ret_1d": 2, "rv_21": 2, "rv_63": 2, "rv_252": 2, "park_21": 2, "volume_ratio_21": 2, "vix": 3,
    "corr_jpm_vix_63": 2, "div_yield": 3, "r_3m": 30, "r_6m": 30, "r_1y": 30, "slope_10y_3m": 10,
    "rate_mom_21": 30, "rate_mom_63": 30, "sent_news": 5,
}
MAX_DIVIDEND_GAP_DAYS = 100   # quarterly payer


def longest_flat_run(s: pd.Series) -> int:
    change = s.ne(s.shift()).cumsum()
    return int(change.value_counts().max())


def quality_rules(df: pd.DataFrame) -> list[dict]:
    rules = []

    def add(rule, kind, ok, detail):
        rules.append({"rule": rule, "type": kind, "passed": bool(ok), "detail": detail})

    feats = list(FEATURES)
    missing = [c for c in feats + ["close"] if c not in df.columns]
    add("All documented features present", "schema", not missing, "none missing" if not missing else str(missing))
    nonfloat = [c for c in feats if not pd.api.types.is_float_dtype(df[c])]
    add("Every feature is numeric (float)", "schema", not nonfloat, "all float" if not nonfloat else str(nonfloat))
    add("Dates unique and strictly increasing", "calendar", df.index.is_unique and df.index.is_monotonic_increasing,
        f"{len(df)} dates, {df.index.min().date()} to {df.index.max().date()}")
    wk = int((df.index.day_of_week >= 5).sum())
    add("No weekend dates", "calendar", wk == 0, f"{wk} weekend rows")
    gaps = df.index.to_series().diff().dt.days.max()
    add("No calendar gap over 4 days (long weekends only)", "calendar", gaps <= 4, f"largest gap {int(gaps)} days")
    blanks = int(df[feats].isna().sum().sum())
    infs = int(np.isinf(df[feats].to_numpy()).sum())
    add("No blank or infinite values", "completeness", blanks == 0 and infs == 0, f"{blanks} blanks, {infs} infinite")
    bad = {c: int((~df[c].between(*RANGES[c])).sum()) for c in feats if (~df[c].between(*RANGES[c])).any()}
    add("Every value inside its plausible range", "validity", not bad, "all in range" if not bad else str(bad))
    flat = {c: longest_flat_run(df[c]) for c in feats}
    stale = {c: flat[c] for c in MAX_FLAT if flat[c] > MAX_FLAT[c]}
    add(f"No daily feature frozen longer than its limit ({len(MAX_FLAT)} features)", "staleness", not stale,
        "all within limits" if not stale else str(stale))
    jpm = pd.read_csv(RAW_DIR / "yahoo_jpm_daily.csv", index_col="date", parse_dates=True)
    pay = jpm.index[jpm["dividends"] > 0]
    pay = pay[(pay >= df.index.min() - pd.Timedelta(days=120)) & (pay <= df.index.max())]
    gap = int(pay.to_series().diff().dt.days.max())
    add("Dividends arrive at least every 100 days", "staleness", gap <= MAX_DIVIDEND_GAP_DAYS,
        f"{len(pay)} payments, largest gap {gap} days")
    dy = float((df.div_yield - df.div_ttm / df.close).abs().max())
    add("div_yield equals div_ttm / close", "consistency", dy < 1e-6, f"max gap {dy:.1e}")
    mom = (df.rate_mom_21 - (df.r_1y - df.r_1y.shift(21))).iloc[21:].abs().max()
    add("rate_mom_21 equals the 21-day change in r_1y", "consistency", mom < 1e-9, f"max gap {mom:.1e}")
    ret = (df.ret_1d - np.log(df.close / df.close.shift())).iloc[1:].abs().max()
    add("ret_1d equals the log change in close", "consistency", ret < 1e-5, f"max gap {ret:.1e}")
    add("Volatility features positive", "validity", (df[["rv_21", "rv_63", "rv_252", "park_21"]] > 0).all().all(),
        "all positive")
    return rules, flat


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index on the expected sample's quantile bins."""
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # (almost) constant in training: any change is a shift
        return float("inf") if not np.allclose(actual, expected[0]) else 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def band(v: float) -> str:
    return "stable" if v < 0.10 else "moderate shift" if v < 0.25 else "large shift"


def rolling_rank(s: pd.Series, window: int = 252) -> pd.Series:
    """Point-in-time percentile of each value within the past year (itself included).

    I also tried an expanding window (all history); it did not help, because the test
    year sits at historical extremes for many features (e.g. rates at 15-year highs).
    """
    return s.rolling(window, min_periods=window).rank(pct=True)


def stability(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    n = len(df)
    i1, i2 = int(round(SPLIT[0] * n)), int(round((SPLIT[0] + SPLIT[1]) * n))
    tr, va, te = df.iloc[:i1], df.iloc[i1:i2], df.iloc[i2:]
    rows = []
    for c in FEATURES:
        p_va, p_te = psi(tr[c].to_numpy(), va[c].to_numpy()), psi(tr[c].to_numpy(), te[c].to_numpy())
        rows.append({"feature": c, "group": FEATURES[c][0],
                     "train_mean": tr[c].mean(), "val_mean": va[c].mean(), "test_mean": te[c].mean(),
                     "psi_val": p_va, "psi_test": p_te,
                     "ks_test": stats.ks_2samp(tr[c], te[c]).statistic,
                     "band_test": band(p_te)})
        # Same test after a point-in-time 1-year rolling percentile rank (first 252 days are warm-up)
        rk = rolling_rank(df[c])
        rtr, rte = rk.iloc[252:i1].dropna(), rk.iloc[i2:]
        rows[-1]["psi_test_ranked"] = psi(rtr.to_numpy(), rte.to_numpy())
        rows[-1]["band_test_ranked"] = band(rows[-1]["psi_test_ranked"])
    out = pd.DataFrame(rows)
    split = {"train": [str(tr.index[0].date()), str(tr.index[-1].date()), len(tr)],
             "validation": [str(va.index[0].date()), str(va.index[-1].date()), len(va)],
             "test": [str(te.index[0].date()), str(te.index[-1].date()), len(te)]}
    return out, split


def run(write: bool = True) -> dict:
    df = pd.read_parquet(PROC / "features_daily.parquet")
    rules, flat = quality_rules(df)
    stab, split = stability(df)
    passed = sum(r["passed"] for r in rules)
    for r in rules:
        print(f"  [{'PASS' if r['passed'] else 'FAIL'}] ({r['type']}) {r['rule']}: {r['detail']}")
    print(f"Data-quality rules: {passed}/{len(rules)} passed")
    counts = stab.band_test.value_counts().to_dict()
    counts_r = stab.band_test_ranked.value_counts().to_dict()
    print("Feature stability, train vs test (PSI):", counts, "| after 1-year rolling rank:", counts_r)
    report = {"rules_passed": passed, "rules_total": len(rules), "rules": rules, "longest_flat_run_days": flat,
              "split": split, "stability_counts_test": counts, "stability_counts_test_ranked": counts_r}
    if write:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "quality_report.json").write_text(json.dumps(report, indent=2))
        stab.to_csv(OUT / "feature_stability.csv", index=False)
    return {"report": report, "stability": stab}


def main():
    ap = argparse.ArgumentParser(description="Week 2 addendum: data quality and feature stability")
    ap.add_argument("--check", action="store_true")
    res = run(write=not ap.parse_args().check)
    if res["report"]["rules_passed"] != res["report"]["rules_total"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
