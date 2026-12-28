"""Week 4: baseline BSM performance against a synthetic chooser benchmark.

No chooser option trades on an exchange, so there is no chooser price to download.
Instead I build the benchmark myself from Rubinstein's decomposition

    V = C(S, K, T2) + e^{-q tau} P(S, K*, T1),

pricing each leg at the implied volatility (IV) that listed JPM calls and puts show for
that strike and expiry. That is the market's price for the two legs, so it is the market
price of the chooser. The BSM baseline then prices the same chooser with a single
historical volatility (HV), as the paper did, and the error is the gap between the two.

Two stages:
1. ``build_option_table``  (local only: needs the cached Massive bars, see pull_week4.py)
   listed option bars -> implied volatility per contract and day
   -> data/processed/week4/option_iv.csv (committed; no raw prices)
2. ``run``  (offline, also in CI) everything else, from option_iv.csv and data/raw/week4/

Usage:  python -m src.week4_run --build    # stage 1 then stage 2
        python -m src.week4_run            # stage 2 only, writes outputs
        python -m src.week4_run --check    # stage 2 only, checks, writes nothing
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from .data_sources import massive
from .data_sources.config import RAW_DIR, ROOT
from .models import bsm, pricing
from .models.params import load_config

RAW4 = RAW_DIR / "week4"
OUT = ROOT / "data" / "processed" / "week4"
DOC = ROOT / "deliverables" / "week4"
ANN = 252


# ---------------------------------------------------------------------------
# Market inputs (spot, volatility, rates, dividends, VIX, news tone)
# ---------------------------------------------------------------------------
def zero_rates(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Treasury yields known before each day (previous trading day, as in Week 2), as
    continuously compounded rates for 0.25, 0.5 and 1 year."""
    fred = pd.read_csv(RAW4 / "fred_daily.csv", index_col="date", parse_dates=True).ffill()
    prev = fred.shift(1).reindex(index, method="ffill") / 100
    # DTB3 is quoted on a bank-discount basis; convert it to a bond-equivalent yield first
    d = prev.DTB3
    prev["DTB3"] = 365 * d / (360 - 91 * d)
    cc = 2 * np.log1p(prev / 2)    # bond-equivalent (semiannual) yield -> continuous
    return cc.rename(columns={"DTB3": 0.25, "DGS6MO": 0.5, "DGS1": 1.0})


def load_market() -> pd.DataFrame:
    """Daily inputs from 2023 to 2026 (the extra year lets 252-day volatility exist)."""
    jpm = pd.read_csv(RAW4 / "yahoo_jpm_daily.csv", index_col="date", parse_dates=True)
    vix = pd.read_csv(RAW4 / "yahoo_vix_daily.csv", index_col="date", parse_dates=True).close
    m = pd.DataFrame(index=jpm.index)
    m["spot"] = jpm.close.round(2)
    r = np.log(jpm.close).diff()
    for n in (21, 63, 252):                                   # same formulas as Week 2
        m[f"rv_{n}"] = r.rolling(n).std(ddof=1) * np.sqrt(ANN)
    m["park_21"] = np.sqrt((np.log(jpm.high / jpm.low) ** 2).rolling(21).mean() * ANN / (4 * np.log(2)))
    # Dividend yield: latest declared quarterly dividend x 4 / price (the "indicated" yield).
    # JPM raised its dividend twice in 2025, so the trailing sum would lag.
    last_div = jpm.dividends.where(jpm.dividends > 0).ffill()
    m["div_yield"] = 4 * last_div / jpm.close
    m["vix"] = vix.reindex(m.index).ffill()
    rates = zero_rates(m.index)
    for T in rates.columns:
        m[f"r_{T}"] = rates[T]
    tone = pd.read_csv(RAW4 / "gdelt_jpm_tone_daily.csv", index_col="date", parse_dates=True).tone
    # 5-day average news tone, known before the day (shifted by one calendar day)
    m["tone_5d"] = tone.rolling(5, min_periods=3).mean().shift(1).reindex(m.index, method="ffill")
    return m


# ---------------------------------------------------------------------------
# Stage 1: listed options -> implied volatility (local, needs the bar cache)
# ---------------------------------------------------------------------------
def load_bars(cfg: dict) -> pd.DataFrame:
    b = cfg["benchmark"]
    sel = pd.read_csv(RAW4 / "option_contracts_selected.csv", parse_dates=["expiration_date"])
    rows, missing = [], 0
    for c in sel.itertuples():
        end = min(c.expiration_date, pd.Timestamp(b["eval_end"])).strftime("%Y-%m-%d")
        bars = massive.cached_bars(c.ticker, b["eval_start"], end)
        if bars is None:
            missing += 1
            continue
        for x in bars:
            rows.append((x["t"], c.ticker, c.contract_type == "call", c.strike_price, c.expiration_date,
                         x["c"], x.get("vw", np.nan), x["v"], x.get("n", 0)))
    df = pd.DataFrame(rows, columns=["t", "ticker", "is_call", "strike", "expiry", "close", "vwap", "volume", "trades"])
    # bar timestamps are midnight New York time in epoch milliseconds
    df["date"] = pd.to_datetime(df.t, unit="ms", utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    df.attrs["contracts_missing"] = missing
    df.attrs["contracts_total"] = len(sel)
    return df.drop(columns="t")


def implied_carry(df: pd.DataFrame, b: dict) -> np.ndarray:
    """Market-implied dividend yield for each day, from put-call parity.

    For a call and a put with the same strike and expiry (European values: listed price
    minus the early-exercise premium), C - P = S e^{-qT} - K e^{-rT}, so
    q = -ln((C - P + K e^{-rT}) / S) / T. I take the median over that day's near-the-money
    pairs (0.95 to 1.05 x spot) with at least 3 months to expiry; shorter ones are too
    noisy because of the 1/T. It absorbs anything that shifts the forward price: the exact
    dividend dates and amounts, and any gap between Treasury yields and the rate option
    traders actually use. Days without a pair keep the indicated yield.
    """
    euro = df.close - df.eep
    near = df.moneyness.between(0.95, 1.05) & (df.tenor >= 0.25)
    c = df[near & df.is_call].assign(e=euro).set_index(["date", "expiry", "strike"]).e
    p = df[near & ~df.is_call].assign(e=euro).set_index(["date", "expiry", "strike"]).e
    pair = pd.concat({"c": c, "p": p}, axis=1).dropna().reset_index()
    pair = pair.merge(df.drop_duplicates(["date", "expiry"])[["date", "expiry", "spot", "rate", "tenor"]],
                      on=["date", "expiry"])
    x = (pair.c - pair.p + pair.strike * np.exp(-pair.rate * pair.tenor)) / pair.spot
    pair["q"] = -np.log(x.where(x > 0)) / pair.tenor
    per_day = pair.groupby("date").q.median()
    q = df.date.map(per_day).to_numpy(float)
    q = np.where(np.isnan(q), df.div_yield.to_numpy(float), q)
    return np.clip(q, -0.05, 0.10)


def build_option_table(cfg: dict | None = None, write: bool = True, price: str = "close",
                       american: bool = True, bars: pd.DataFrame | None = None) -> pd.DataFrame:
    """Listed option trades -> implied volatilities.

    price     "close" (last trade of the day, the default) or "vwap" (volume-weighted
              average trade price; used in the Week 4 supplement's sensitivity tests)
    american  remove the early-exercise premium before inverting (default); False treats
              listed prices as European (sensitivity test)
    write     False returns the table without writing data/processed/week4/
    """
    cfg = cfg or load_config()
    b = cfg["benchmark"]
    m = load_market()
    df = (load_bars(cfg) if bars is None else bars).copy()
    if price == "vwap":
        df["close"] = df.vwap.where(df.vwap > 0, df.close)
    missing = df.attrs.get("contracts_missing", 0)
    df = df[(df.date >= b["eval_start"]) & (df.date <= b["eval_end"])].merge(
        m[["spot", "div_yield", "rv_252", "r_0.25", "r_0.5", "r_1.0"]], left_on="date", right_index=True)
    df["days"] = (df.expiry - df.date).dt.days
    df["tenor"] = df.days / 365
    df["moneyness"] = df.strike / df.spot
    df["rate"] = [np.interp(t, [0.25, 0.5, 1.0], [a, c, d]) for t, a, c, d in
                  zip(df.tenor, df["r_0.25"], df["r_0.5"], df["r_1.0"])]
    keep = ((df.days >= b["min_days"]) & (df.close >= b["min_price"]) & (df.trades >= b["min_trades"])
            & np.where(df.is_call, df.moneyness >= b["call_min_moneyness"], df.moneyness <= b["put_max_moneyness"]))
    n_raw = len(df)
    df = df[keep].reset_index(drop=True)
    t0 = time.perf_counter()
    # Pass 1: implied volatility with the indicated dividend yield
    solve = pricing.implied_vol_american if american else (
        lambda *a: (pricing.implied_vol_european(*a), np.zeros(len(df))))
    iv, eep = solve(df.close, df.spot, df.strike, df.tenor, df.rate, df.div_yield, df.is_call)
    df["iv_indicated_q"] = iv
    # Pass 2: replace the dividend yield with the market-implied carry for each expiry and day
    df["carry_q"] = implied_carry(df.assign(eep=eep), b)
    iv, eep = solve(df.close, df.spot, df.strike, df.tenor, df.rate, df.carry_q, df.is_call)
    secs = time.perf_counter() - t0
    df["iv"], df["eep"] = iv, eep
    # Listed-option errors of plain European BSM with historical volatility (the paper's model)
    df["err_bsm_hv"] = pricing.bs_price(df.spot, df.strike, df.tenor, df.rate, df.div_yield, df.rv_252, df.is_call) - df.close
    df["rel_err_bsm_hv"] = df.err_bsm_hv / df.close
    df = df[np.isfinite(df.iv)].reset_index(drop=True)
    cols = ["date", "ticker", "is_call", "strike", "expiry", "days", "tenor", "moneyness", "volume", "trades",
            "spot", "rate", "div_yield", "carry_q", "iv", "iv_indicated_q", "eep", "err_bsm_hv", "rel_err_bsm_hv"]
    out = df[cols].sort_values(["date", "expiry", "strike", "is_call"])
    if not write:
        return out.reset_index(drop=True)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "option_iv.csv", index=False, float_format="%.6g")
    (OUT / "option_iv_meta.json").write_text(json.dumps(
        {"bars_in_window": n_raw, "rows_with_iv": len(out), "iv_seconds": round(secs, 2),
         "contracts_selected": int(pd.read_csv(RAW4 / "option_contracts_selected.csv").shape[0]),
         "contracts_not_downloaded": int(missing)}, indent=2))
    print(f"Option table: {n_raw} bars in window, {len(out)} with implied volatility ({secs:.1f} s)")
    return out


# ---------------------------------------------------------------------------
# Stage 2: implied volatility surface and the synthetic chooser benchmark
# ---------------------------------------------------------------------------
def smile_value(g: pd.DataFrame, k: float, spot: float, max_gap: float) -> float:
    """IV at strike k for one expiry on one day, linear in strike.

    Uses the out-of-the-money option at each strike (put below spot, call above), which
    is the liquid side and has almost no early-exercise premium; if only the other side
    traded, that one is used. Extrapolates flat by at most ``max_gap`` dollars.
    """
    otm = g[np.where(g.is_call, g.strike >= spot, g.strike < spot)]
    pts = pd.concat([otm, g[~g.strike.isin(otm.strike)]]).groupby("strike").iv.mean().sort_index()
    if pts.empty or k < pts.index[0] - max_gap or k > pts.index[-1] + max_gap:
        return np.nan
    return float(np.interp(k, pts.index, pts.to_numpy()))


def surface_value(day: pd.DataFrame, k: float, T: float, spot: float, max_gap: float,
                  reach: tuple[float, float] = (0.35, 0.6), in_variance: bool = True) -> float:
    """IV at (strike k, maturity T): smiles of two expiries either side of T, joined
    linearly in total variance w = sigma^2 t (the standard way to interpolate across
    maturities). Returns NaN unless both sides exist.

    Long-dated options trade thinly, so on some days the expiry nearest to T has no trade
    near strike k. Then I step out to the next expiry on that side, as far as ``reach``
    years before or after T.
    """
    tenors = day.groupby("expiry").tenor.first()
    sides = []
    for cand in (tenors[(tenors <= T) & (tenors >= T - reach[0])].sort_values(ascending=False),
                 tenors[(tenors > T) & (tenors <= T + reach[1])].sort_values()):
        for e, t in cand.items():
            v = smile_value(day[day.expiry == e], k, spot, max_gap)
            if np.isfinite(v):
                sides.append((t, v))
                break
    if len(sides) < 2:
        return np.nan
    (t1, s1), (t2, s2) = sides
    if not in_variance:  # sensitivity test: straight line in volatility instead of total variance
        return float(s1 + (s2 - s1) * (T - t1) / (t2 - t1))
    w = s1**2 * t1 + (s2**2 * t2 - s1**2 * t1) * (T - t1) / (t2 - t1)
    return float(np.sqrt(w / T)) if w > 0 else np.nan


def benchmark(opt: pd.DataFrame, m: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Daily synthetic chooser (main contract K = 0.957 S, and at the money) and IVs.

    Optional config keys (used only by the Week 4 supplement's sensitivity tests):
    reach (default [0.35, 0.6]), interp_in_variance (default true), carry ("market" or
    "indicated": price with the declared dividend yield and the IVs read with it).
    """
    b = cfg["benchmark"]
    reach = tuple(b.get("reach", (0.35, 0.6)))
    in_var = b.get("interp_in_variance", True)
    if b.get("carry", "market") == "indicated":
        opt = opt.assign(iv=opt.iv_indicated_q, carry_q=opt.div_yield)
    sv = lambda day, k, T, S: surface_value(day, k, T, S, b["max_strike_gap"], reach, in_var)
    T1, T2 = b["choice_date"], b["expiry"]
    rows = []
    for date, day in opt.groupby("date"):
        x = m.loc[date]
        # the same market-implied carry that was used to read the IVs (one value per day)
        S, q, r1, r2 = x.spot, float(day.carry_q.iloc[0]), x["r_0.5"], x["r_1.0"]
        row = {"date": date, "carry_q": q}
        for tag, mny in (("main", b["moneyness"]), ("atm", b["alt_moneyness"])):
            K = mny * S
            k_star = float(pricing.chooser_from_legs(S, K, T1, T2, q, r1, r2, 0.3, 0.3)[3])
            sc = sv(day, K, T2, S)
            sp = sv(day, k_star, T1, S)
            row[f"{tag}_K"], row[f"{tag}_Kstar"] = K, k_star
            row[f"{tag}_iv_call"], row[f"{tag}_iv_put"] = sc, sp
        row["iv_atm_1y"] = sv(day, S, 1.0, S)
        row["iv_atm_6m"] = sv(day, S, 0.5, S)
        rows.append(row)
    bm = pd.DataFrame(rows).set_index("date").join(m)
    for tag in ("main", "atm"):
        v, c, p, _ = pricing.chooser_from_legs(bm.spot, bm[f"{tag}_K"], T1, T2, bm.carry_q, bm["r_0.5"], bm["r_1.0"],
                                               bm[f"{tag}_iv_call"], bm[f"{tag}_iv_put"])
        bm[f"{tag}_benchmark"], bm[f"{tag}_call_leg"], bm[f"{tag}_put_leg"] = v, c, p
        sigmas = {s: bm[s] for s in b["hv_sources"]}
        sigmas["paper_sigma"] = pd.Series(b["paper_sigma"], index=bm.index)
        sigmas["iv_atm_1y"] = bm.iv_atm_1y
        for name, sig in sigmas.items():
            # every model uses the same rates and carry as the benchmark, so only volatility differs
            bm[f"{tag}_{name}"] = pricing.chooser_from_legs(bm.spot, bm[f"{tag}_K"], T1, T2, bm.carry_q,
                                                            bm["r_0.5"], bm["r_1.0"], sig, sig)[0]
        # bounds at the market IV for strike K and expiry T2: max(C, P) <= chooser <= C + P
        c2 = pricing.bs_price(bm.spot, bm[f"{tag}_K"], T2, bm["r_1.0"], bm.carry_q, bm[f"{tag}_iv_call"], True)
        p2 = pricing.bs_price(bm.spot, bm[f"{tag}_K"], T2, bm["r_1.0"], bm.carry_q, bm[f"{tag}_iv_call"], False)
        bm[f"{tag}_lower"], bm[f"{tag}_upper"] = np.maximum(c2, p2), c2 + p2
    return bm


# ---------------------------------------------------------------------------
# Error metrics and limitation analysis
# ---------------------------------------------------------------------------
MODEL_LABELS = {"rv_21": "HV 21-day", "rv_63": "HV 63-day", "rv_252": "HV 252-day (paper's method)",
                "park_21": "Parkinson 21-day", "paper_sigma": "Paper's fixed 28.2%",
                "iv_atm_1y": "Single 1-year ATM IV"}


def metrics(err: pd.Series, bench: pd.Series) -> dict:
    e = err.dropna()
    b = bench.reindex(e.index)
    return {"n": int(len(e)), "MAE": float(e.abs().mean()), "RMSE": float(np.sqrt((e**2).mean())),
            "bias": float(e.mean()), "MAPE": float((e.abs() / b).mean()),
            "max_abs": float(e.abs().max()) if len(e) else np.nan}


def error_table(bm: pd.DataFrame, tag: str, mask=None, models=None) -> pd.DataFrame:
    models = models or list(MODEL_LABELS)
    d = bm if mask is None else bm[mask]
    # score every model on the same days: those where the benchmark and all models exist
    d = d.dropna(subset=[f"{tag}_benchmark"] + [f"{tag}_{m}" for m in models])
    rows = []
    for mname in models:
        r = metrics(d[f"{tag}_{mname}"] - d[f"{tag}_benchmark"], d[f"{tag}_benchmark"])
        rows.append({"model": mname, "label": MODEL_LABELS[mname], **r})
    return pd.DataFrame(rows)


def regime_tables(bm: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    b = cfg["benchmark"]
    s0, s1 = b["stress_window"]
    # terciles of news tone among the days that are scored (an after-the-fact breakdown)
    tone_q = bm.tone_5d.where(bm.main_benchmark.notna()).rank(pct=True)
    masks = {
        "all days": None,
        f"VIX <= {b['high_vol_vix']:.0f}": bm.vix <= b["high_vol_vix"],
        f"VIX > {b['high_vol_vix']:.0f}": bm.vix > b["high_vol_vix"],
        "April 2025 sell-off": (bm.index >= s0) & (bm.index <= s1),
        "news tone: most negative third": tone_q <= 1 / 3,
        "news tone: middle third": (tone_q > 1 / 3) & (tone_q <= 2 / 3),
        "news tone: most positive third": tone_q > 2 / 3,
    }
    out = []
    for name, mk in masks.items():
        t = error_table(bm, "main", mk)
        t.insert(0, "regime", name)
        out.append(t)
    return pd.concat(out, ignore_index=True)


def robustness(bm: pd.DataFrame, cfg: dict, limit: float = 5.0) -> dict:
    """HV-252 and ATM-IV errors without the days where the benchmark itself looks stale.

    A day is dropped if the single 1-year ATM IV model misses the benchmark by more than
    ``limit`` dollars: with the market's own volatility level, a miss that large means one
    benchmark leg came from a trade that no longer matched the closing stock price.
    """
    b = cfg["benchmark"]
    bad = (bm.main_iv_atm_1y - bm.main_benchmark).abs() > limit
    keep = bm[~bad]
    s0, s1 = b["stress_window"]
    hi = keep.vix > b["high_vol_vix"]
    apr = (keep.index >= s0) & (keep.index <= s1)
    mae = lambda d, m: float(error_table(d, "main").set_index("model").loc[m, "MAE"])
    return {"dropped": int(bad.sum()),
            "dates": ", ".join(d.strftime("%-d %b %Y") for d in bm.index[bad]),
            "mae": {"AllC": mae(keep, "rv_252"), "AllF": mae(keep, "iv_atm_1y"),
                    "HiC": mae(keep[hi], "rv_252"), "HiF": mae(keep[hi], "iv_atm_1y"),
                    "AprC": mae(keep[apr], "rv_252"), "AprF": mae(keep[apr], "iv_atm_1y")}}


def listed_errors(opt: pd.DataFrame) -> pd.DataFrame:
    """BSM (European, HV 252-day) vs listed option closes, by side, moneyness and tenor."""
    o = opt.copy()
    o["side"] = np.where(o.is_call, "call", "put")
    o["tenor_bucket"] = pd.cut(o.tenor, [0, 0.25, 0.5, 1.0, 5], labels=["1-3m", "3-6m", "6-12m", ">12m"])
    o["mny_bucket"] = pd.cut(o.moneyness, [0, 0.95, 0.99, 1.01, 1.05, 5],
                             labels=["<0.95", "0.95-0.99", "0.99-1.01", "1.01-1.05", ">1.05"])
    rows = [{"group": "all", "level": "all", **_lm(o)}]
    for col in ("side", "tenor_bucket", "mny_bucket"):
        for lvl, g in o.groupby(col, observed=True):
            rows.append({"group": col, "level": str(lvl), **_lm(g)})
    return pd.DataFrame(rows)


def _lm(g: pd.DataFrame) -> dict:
    e = g.err_bsm_hv
    return {"n": len(g), "MAE": e.abs().mean(), "RMSE": np.sqrt((e**2).mean()), "bias": e.mean(),
            "median_rel_err": g.rel_err_bsm_hv.median(), "mean_iv": g.iv.mean(), "mean_eep": g.eep.mean()}


def vega_decomposition(bm: pd.DataFrame, cfg: dict) -> dict:
    """How much of the HV error is just 'wrong volatility': error ~ vega x (HV - IV)."""
    b = cfg["benchmark"]
    S, K = bm.spot, bm.main_K
    h = 1e-4
    up = pricing.chooser_from_legs(S, K, b["choice_date"], b["expiry"], bm.carry_q, bm["r_0.5"], bm["r_1.0"],
                                   bm.iv_atm_1y + h, bm.iv_atm_1y + h)[0]
    dn = pricing.chooser_from_legs(S, K, b["choice_date"], b["expiry"], bm.carry_q, bm["r_0.5"], bm["r_1.0"],
                                   bm.iv_atm_1y - h, bm.iv_atm_1y - h)[0]
    vega = pd.Series((up - dn) / (2 * h), index=bm.index)
    pred = vega * (bm.rv_252 - bm.iv_atm_1y)
    err = bm.main_rv_252 - bm.main_benchmark
    ok = pred.notna() & err.notna()
    r2 = 1 - ((err - pred)[ok] ** 2).sum() / ((err[ok] - err[ok].mean()) ** 2).sum()
    bm["chooser_vega"] = vega
    return {"vega_mean": float(vega[ok].mean()), "r2_vega_times_vol_gap": float(r2),
            "smile_term_part_mean": float((bm.main_iv_atm_1y - bm.main_benchmark).mean())}


def parity_check(opt: pd.DataFrame) -> dict:
    """Call and put IV at the same strike, expiry and day should match (put-call parity).
    Reported with the indicated dividend yield and with the market-implied carry."""
    out = {}
    fit = opt.moneyness.between(0.95, 1.05) & (opt.tenor >= 0.25)   # the pairs the carry is fitted on
    for tag, col, rows in (("indicated", "iv_indicated_q", opt), ("implied", "iv", opt),
                           ("implied_out_of_sample", "iv", opt[~fit])):
        both = rows.pivot_table(index=["date", "expiry", "strike"], columns="is_call", values=col).dropna()
        gap = both[True] - both[False]
        out[tag] = {"pairs": int(len(gap)), "median_gap": float(gap.median()), "median_abs_gap": float(gap.abs().median())}
    q = opt.drop_duplicates("date")
    out["carry_minus_indicated_median"] = float((q.carry_q - q.div_yield).median())
    out["pairs"], out["median_gap"] = out["implied"]["pairs"], out["implied"]["median_gap"]
    return out


def timing() -> dict:
    """Speed of the optimized code (seconds), on this machine."""
    rng = np.random.default_rng(0)
    n = 100_000
    S, K = rng.uniform(200, 330, n), rng.uniform(180, 360, n)
    T, sig = rng.uniform(0.1, 1.5, n), rng.uniform(0.15, 0.6, n)
    ic = rng.random(n) < 0.5
    out = {}
    t = time.perf_counter()
    for i in range(2000):
        bsm.chooser_closed_form(S[i], K[i], 0.5, 1.0, 0.04, 0.02, sig[i])
    out["chooser_loop_per_1k"] = (time.perf_counter() - t) / 2
    t = time.perf_counter()
    pricing.chooser_from_legs(S, K, 0.5, 1.0, 0.02, 0.04, 0.04, sig, sig)
    out["chooser_vector_per_1k"] = (time.perf_counter() - t) / (n / 1000)
    p = pricing.bs_price(S, K, T, 0.04, 0.02, sig, ic)
    t = time.perf_counter()
    pricing.implied_vol_european(p, S, K, T, 0.04, 0.02, ic)
    out["iv_european_per_1k"] = (time.perf_counter() - t) / (n / 1000)
    t = time.perf_counter()
    pricing.american_crr(S[:10_000], K[:10_000], T[:10_000], 0.04, 0.02, sig[:10_000], ic[:10_000], 150)
    out["american_crr150_per_1k"] = (time.perf_counter() - t) / 10
    t = time.perf_counter()
    bsm.chooser_monte_carlo(300.0, 287.2, 0.5, 1.0, 0.04, 0.02, 0.25, n_paths=1_000_000, seed=1)
    out["monte_carlo_1M_paths"] = time.perf_counter() - t
    return out


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------
def validate(opt, bm, res, cfg) -> list[dict]:
    checks = []

    def add(name, ok, detail):
        checks.append({"check": name, "passed": bool(ok), "detail": detail})

    b = cfg["benchmark"]
    m = load_market().loc[b["eval_start"]:b["eval_end"]]
    days = len(m)
    cov = bm.main_benchmark.notna().sum() / days
    add("Benchmark exists on at least 90% of trading days", cov >= 0.9,
        f"{bm.main_benchmark.notna().sum()} of {days} days ({cov:.1%})")
    flat = pricing.chooser_from_legs(156.7, 150, 0.5, 1.0, 0.0233, 0.0015, 0.0015, 0.282, 0.282)[0]
    add("Leg-wise chooser equals Week 3 closed form with flat inputs", abs(flat - 29.129924) < 1e-5, f"{float(flat):.6f}")
    rng = np.random.default_rng(3)
    s = rng.uniform(0.1, 0.9, 500)
    k = rng.uniform(200, 300, 500)
    p = pricing.bs_price(250, k, 0.7, 0.04, 0.02, s, True)
    iv = pricing.implied_vol_european(p, 250, k, 0.7, 0.04, 0.02, True)
    add("Implied-vol solver recovers the input volatility", np.nanmax(abs(iv - s)) < 1e-6,
        f"max error {np.nanmax(abs(iv - s)):.1e}")
    am = float(pricing.american_crr(50, 50, 5 / 12, 0.10, 0.0, 0.40, False, 1000))
    add("Binomial American put matches the textbook value (Hull: 4.28)", abs(am - 4.28) < 0.01, f"{am:.3f}")
    valid = bm.dropna(subset=["main_benchmark"])
    inside = ((valid.main_benchmark >= valid.main_lower - 1e-9) & (valid.main_benchmark <= valid.main_upper + 1e-9)).mean()
    add("Benchmark inside the no-arbitrage bounds max(C, P) <= V <= C + P", inside == 1.0,
        f"{inside:.1%} of {len(valid)} days")
    tv = valid.dropna(subset=["iv_atm_6m", "iv_atm_1y"])
    calendar = (tv.iv_atm_1y**2 * 1.0 >= tv.iv_atm_6m**2 * 0.5).mean()
    add("Total variance rises with maturity (6m to 1y at the money) on >= 95% of days", calendar >= 0.95,
        f"{calendar:.1%} of {len(tv)} days")
    add("Implied volatilities in a sane range (5%-150%)", opt.iv.between(0.05, 1.5).mean() > 0.99,
        f"{opt.iv.between(0.05, 1.5).mean():.2%} of {len(opt)} inside")
    pc = res["parity"]
    oos = pc["implied_out_of_sample"]
    add("Call and put IVs agree on pairs not used to fit the carry (median gap < 0.5 vol point)",
        abs(oos["median_gap"]) < 0.005,
        f"{pc['indicated']['median_gap'] * 100:+.2f} -> {oos['median_gap'] * 100:+.2f} vol points "
        f"over {oos['pairs']} pairs")
    add("Market-implied carry close to the indicated dividend yield (median within 1%)",
        abs(pc["carry_minus_indicated_median"]) < 0.01, f"median difference {pc['carry_minus_indicated_median'] * 100:+.2f}%")
    add("Early-exercise premium small for the options used (median < $0.05)", opt.eep.median() < 0.05,
        f"median ${opt.eep.median():.3f}, mean ${opt.eep.mean():.3f}")
    add("Vega x vol gap explains most of the HV-252 error (R^2 > 0.8)", res["vega"]["r2_vega_times_vol_gap"] > 0.8,
        f"R^2 = {res['vega']['r2_vega_times_vol_gap']:.3f}")
    return checks


# ---------------------------------------------------------------------------
def tex(text: str) -> str:
    """Plain text -> LaTeX (for check names, details and labels)."""
    for a, b in (("\\", "\\textbackslash{}"), ("%", "\\%"), ("$", "\\$"), ("&", "\\&"), ("#", "\\#"),
                 ("_", "\\_"), ("->", "$\\to$"), ("<=", "$\\le$"), (">=", "$\\ge$"),
                 ("<", "$<$"), (">", "$>$"), ("^2", "$^2$")):
        text = text.replace(a, b)
    return text


def money(x: float) -> str:
    if not np.isfinite(x):
        raise ValueError("refusing to write a NaN into the report")
    return f"$-$\\${abs(x):.2f}" if x < 0 else f"\\${x:.2f}"


def _write_numbers(res: dict, bm: pd.DataFrame, opt: pd.DataFrame, cfg: dict) -> None:
    e = res["errors_main"].set_index("model")
    ea = res["errors_atm"].set_index("model")
    rg = res["regimes"]
    lines = ["% generated by src/week4_run.py - do not edit"]

    def mac(name, val):
        lines.append(f"\\newcommand{{\\{name}}}{{{val}}}")

    v = bm.dropna(subset=["main_benchmark"])
    mac("fDays", f"{len(v):,}")
    mac("fStart", v.index[0].strftime("%-d %B %Y"))
    mac("fEnd", v.index[-1].strftime("%-d %B %Y"))
    mac("fOptRows", f"{len(opt):,}")
    mac("fContracts", f"{opt.ticker.nunique():,}")
    mac("fBenchMean", money(v.main_benchmark.mean()))
    mac("fBenchMin", money(v.main_benchmark.min()))
    mac("fBenchMax", money(v.main_benchmark.max()))
    mac("fIVmean", f"{v.iv_atm_1y.mean() * 100:.1f}\\%")
    mac("fHVmean", f"{v.rv_252.mean() * 100:.1f}\\%")
    for key, mname in (("A", "rv_21"), ("B", "rv_63"), ("C", "rv_252"), ("D", "park_21"), ("E", "paper_sigma"), ("F", "iv_atm_1y")):
        mac(f"fMAE{key}", money(e.loc[mname, "MAE"]))
        mac(f"fRMSE{key}", money(e.loc[mname, "RMSE"]))
        mac(f"fBias{key}", money(e.loc[mname, "bias"]))
        mac(f"fMAPE{key}", f"{e.loc[mname, 'MAPE'] * 100:.1f}\\%")
        mac(f"fMAEatm{key}", money(ea.loc[mname, "MAE"]))
    for i, reg in enumerate(rg.regime.unique()):
        t = rg[(rg.regime == reg) & (rg.model == "rv_252")].iloc[0]
        mac(f"fReg{'ABCDEFG'[i]}MAE", money(t.MAE))
        mac(f"fReg{'ABCDEFG'[i]}N", f"{int(t.n)}")
    mac("fVegaRsq", f"{res['vega']['r2_vega_times_vol_gap']:.2f}")
    mac("fVega", money(res["vega"]["vega_mean"] / 100))
    mac("fParityGapBefore", f"{res['parity']['indicated']['median_gap'] * 100:+.2f}")
    mac("fParityGap", f"{res['parity']['implied']['median_gap'] * 100:+.2f}")
    mac("fCarryDiff", f"{res['parity']['carry_minus_indicated_median'] * 100:+.2f}\\%")
    mac("fParityPairs", f"{res['parity']['pairs']:,}")
    oos = res["parity"]["implied_out_of_sample"]
    mac("fParityGapOOS", f"{oos['median_gap'] * 100:+.2f}")
    mac("fParityPairsOOS", f"{oos['pairs']:,}")
    mac("fErrDays", f"{int(e.loc['rv_252', 'n'])}")
    # Sensitivity: drop the days where even the best one-volatility model misses by more than $5.
    # On those days the benchmark itself is suspect (a leg built from a stale trade, e.g. 9 April 2025,
    # when JPM rose 8% after the last trade in some long-dated puts).
    rb = res["robust"]
    mac("fRobDrop", f"{rb['dropped']}")
    mac("fRobDates", rb["dates"])
    for k, v in rb["mae"].items():
        mac(f"fRob{k}", money(v))
    le = res["listed"].set_index(["group", "level"])
    mac("fListedMAE", money(le.loc[("all", "all"), "MAE"]))
    mac("fListedRMSE", money(le.loc[("all", "all"), "RMSE"]))
    mac("fListedBias", money(le.loc[("all", "all"), "bias"]))
    mac("fListedN", f"{int(le.loc[('all', 'all'), 'n']):,}")
    t = res["timing"]
    mac("fSpeedup", f"{t['chooser_loop_per_1k'] / t['chooser_vector_per_1k']:,.0f}")
    mac("fChecks", f"{sum(c['passed'] for c in res['checks'])}/{len(res['checks'])}")
    # Table bodies, so the report never retypes a number
    def row(t):
        return (f"{tex(t.label)} & {t.n} & {t.MAE:.2f} & {t.RMSE:.2f} & {t.bias:+.2f} & {t.MAPE * 100:.1f}\\% \\\\")
    lines.append("\\newcommand{\\fErrorRows}{" + "\n".join(row(t) for t in res["errors_main"].itertuples()) + "}")
    lines.append("\\newcommand{\\fErrorRowsATM}{" + "\n".join(row(t) for t in res["errors_atm"].itertuples()) + "}")
    regs = []
    for reg in rg.regime.unique():
        g = rg[rg.regime == reg].set_index("model")
        regs.append(f"{tex(reg)} & {int(g.loc['rv_252', 'n'])} & " + " & ".join(
            f"{g.loc[m, 'MAE']:.2f}" for m in ("rv_252", "rv_21", "paper_sigma", "iv_atm_1y"))
            + f" & {g.loc['rv_252', 'bias']:+.2f} \\\\")
    lines.append("\\newcommand{\\fRegimeRows}{" + "\n".join(regs) + "}")
    ls = res["listed"]
    lrows = [f"{('All options' if r.group == 'all' else tex(r.level))} & {int(r.n):,} & {r.MAE:.2f} & {r.RMSE:.2f} & "
             f"{r.bias:+.2f} & {r.mean_iv * 100:.1f}\\% \\\\" for r in ls.itertuples()]
    lines.append("\\newcommand{\\fListedRows}{" + "\n".join(lrows) + "}")
    t = res["timing"]
    lines.append("\\newcommand{\\fTimingRows}{"
                 f"Chooser, Week 3 code one at a time & {t['chooser_loop_per_1k'] * 1000:.1f} ms per 1,000 \\\\\n"
                 f"Chooser, vectorized (this week) & {t['chooser_vector_per_1k'] * 1000:.2f} ms per 1,000 \\\\\n"
                 f"European implied volatility & {t['iv_european_per_1k'] * 1000:.2f} ms per 1,000 \\\\\n"
                 f"American price, 150-step tree & {t['american_crr150_per_1k'] * 1000:.1f} ms per 1,000 \\\\\n"
                 f"Monte Carlo chooser, 1M paths & {t['monte_carlo_1M_paths'] * 1000:.0f} ms \\\\" + "}")
    crow = [f"{tex(c['check'])} & {tex(c['detail'])} & "
            f"{'pass' if c['passed'] else 'FAIL'} \\\\" for c in res["checks"]]
    lines.append("\\newcommand{\\fCheckRows}{" + "\n".join(crow) + "}")
    DOC.mkdir(parents=True, exist_ok=True)
    (DOC / "week4_numbers.tex").write_text("\n".join(lines) + "\n")


def run(write: bool = True) -> dict:
    cfg = load_config()
    m = load_market()
    opt = pd.read_csv(OUT / "option_iv.csv", parse_dates=["date", "expiry"])
    bm = benchmark(opt, m, cfg)
    res = {"errors_main": error_table(bm, "main"), "errors_atm": error_table(bm, "atm"),
           "regimes": regime_tables(bm, cfg), "listed": listed_errors(opt),
           "parity": parity_check(opt), "timing": timing()}
    res["vega"] = vega_decomposition(bm, cfg)
    res["robust"] = robustness(bm, cfg)
    res["checks"] = validate(opt, bm, res, cfg)
    for c in res["checks"]:
        print(f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['check']}: {c['detail']}")
    print(res["errors_main"][["label", "n", "MAE", "RMSE", "bias", "MAPE"]].round(3).to_string(index=False))
    if write:
        OUT.mkdir(parents=True, exist_ok=True)
        bm.to_csv(OUT / "benchmark_daily.csv", float_format="%.6g")
        res["errors_main"].to_csv(OUT / "error_metrics_main.csv", index=False, float_format="%.6g")
        res["errors_atm"].to_csv(OUT / "error_metrics_atm.csv", index=False, float_format="%.6g")
        res["regimes"].to_csv(OUT / "error_metrics_by_regime.csv", index=False, float_format="%.6g")
        res["listed"].to_csv(OUT / "listed_option_errors.csv", index=False, float_format="%.6g")
        summary = {k: v for k, v in res.items() if k in ("parity", "timing", "vega", "robust", "checks")}
        (OUT / "week4_results.json").write_text(json.dumps(summary, indent=2, default=float))
        _write_numbers(res, bm, opt, cfg)
    res["benchmark"] = bm
    res["options"] = opt
    return res


def main():
    ap = argparse.ArgumentParser(description="Week 4: synthetic chooser benchmark and BSM error metrics")
    ap.add_argument("--build", action="store_true", help="rebuild option_iv.csv from the cached option bars")
    ap.add_argument("--check", action="store_true", help="run checks only, write nothing")
    a = ap.parse_args()
    if a.build:
        build_option_table()
    res = run(write=not a.check)
    if not all(c["passed"] for c in res["checks"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
