"""Week 4 supplement: how sure can I be about the benchmark, and does news add anything?

The Week 4 benchmark is a price I construct, not one I download, so every construction
choice (which trade price, which filters, how to interpolate the smile, which dividend
yield) could move it. This script

1. Sensitivity tests: rebuilds the benchmark under alternative, equally reasonable
   choices (one change at a time) and re-scores every BSM model. The question is not
   whether the numbers move (they do) but whether the conclusions survive:
     C1  ranking: one market IV < fixed 28.2% < HV 252 < HV 21 and HV 63
     C2  HV 252 underprices on average (negative bias)
     C3  HV 252 errors are larger when VIX > 25
     C4  vega x (HV - IV) explains most of the HV 252 error (R^2 > 0.8)
2. Benchmark uncertainty: the daily spread of the benchmark across those variants, and
   block-bootstrap 95% intervals for the headline error metrics (sampling uncertainty).
3. Sentiment test: does GDELT news tone explain the HV 252 error once the volatility gap
   is accounted for? Ordinary least squares with Newey-West standard errors, because
   errors on neighbouring days are strongly correlated.

Usage:  python -m src.week4_supplement           (needs the cached option bars in data/cache/
                                                    for the data-filter variants; about 5 minutes)
        python -m src.week4_supplement --figures (figures only, from the saved CSVs)
"""

from __future__ import annotations

import argparse
import copy
import json

import numpy as np
import pandas as pd
from scipy.stats import norm

from .data_sources.config import ROOT
from .models.params import load_config
from .week4_run import (MODEL_LABELS, OUT, benchmark, build_option_table, error_table, load_bars, load_market,
                        money, tex, vega_decomposition)

DOC = ROOT / "deliverables" / "week4"
FIG = DOC / "figures"
MODELS = ["iv_atm_1y", "paper_sigma", "rv_252", "rv_63", "rv_21"]

# (key, group, plain description, change). "rebuild" changes re-read implied volatility from the
# cached option prices; "cfg" changes only how the benchmark is assembled from option_iv.csv.
VARIANTS = [
    ("base", "Baseline", "As in the report", {}),
    ("vwap", "Option prices", "Day's average trade price instead of the last trade", {"rebuild": {"price": "vwap"}}),
    ("minp010", "Option prices", "Keep options down to \\$0.10 (report: \\$0.20)", {"rebuild": {"min_price": 0.10}}),
    ("minp050", "Option prices", "Drop options below \\$0.50", {"rebuild": {"min_price": 0.50}}),
    ("trades3", "Option prices", "Require at least 3 trades that day (report: 1)", {"rebuild": {"min_trades": 3}}),
    ("euro", "Option prices", "No early-exercise adjustment (treat listed options as European)",
     {"rebuild": {"american": False}}),
    ("divdecl", "Dividend", "Declared dividend yield instead of the market-implied one", {"cfg": {"carry": "indicated"}}),
    ("gap0", "Smile", "No extrapolation beyond the last traded strike (report: up to \\$5)",
     {"cfg": {"max_strike_gap": 0.0}}),
    ("gap10", "Smile", "Extrapolate up to \\$10 beyond the last traded strike", {"cfg": {"max_strike_gap": 10.0}}),
    ("reach", "Maturity", "Tighter step-out: expiries at most 0.15y below / 0.3y above the target",
     {"cfg": {"reach": [0.15, 0.3]}}),
    ("linvol", "Maturity", "Interpolate maturities linearly in volatility, not total variance",
     {"cfg": {"interp_in_variance": False}}),
    ("k093", "Contract", "Chooser strike 0.93 x spot (report: 0.957)", {"cfg": {"moneyness": 0.93}}),
    ("k100", "Contract", "Chooser strike = spot (at the money)", {"cfg": {"moneyness": 1.0}}),
]


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------
def ols_nw(y: np.ndarray, X: np.ndarray, lags: int = 20) -> dict:
    """OLS with Newey-West (HAC) standard errors.

    Daily errors move slowly (a volatility gap lasts weeks), so ordinary standard errors
    would treat ~480 overlapping days as ~480 independent observations and overstate
    significance. Newey-West widens the standard errors to allow for correlation up to
    ``lags`` days apart (Bartlett weights 1 - l / (lags + 1)).
    """
    n, k = X.shape
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    u = y - X @ beta
    xu = X * u[:, None]
    S = xu.T @ xu
    for lag in range(1, lags + 1):
        w = 1 - lag / (lags + 1)
        g = xu[lag:].T @ xu[:-lag]
        S += w * (g + g.T)
    V = xtx_inv @ S @ xtx_inv
    se = np.sqrt(np.diag(V))
    t = beta / se
    r2 = 1 - (u @ u) / ((y - y.mean()) @ (y - y.mean()))
    return {"beta": beta, "se": se, "t": t, "p": 2 * (1 - norm.cdf(np.abs(t))), "r2": r2, "n": n, "resid": u}


def block_bootstrap(values: np.ndarray, stat, block: int = 20, reps: int = 2000, seed: int = 0) -> tuple:
    """95% interval for stat(values) by moving-block bootstrap (keeps runs of neighbouring days together)."""
    rng = np.random.default_rng(seed)
    n = len(values)
    nb = int(np.ceil(n / block))
    out = np.empty(reps)
    for i in range(reps):
        starts = rng.integers(0, n - block + 1, nb)
        idx = (starts[:, None] + np.arange(block)).ravel()[:n]
        out[i] = stat(values[idx])
    return float(np.nanpercentile(out, 2.5)), float(np.nanpercentile(out, 97.5))


# ---------------------------------------------------------------------------
# 1-2. Sensitivity tests and benchmark uncertainty
# ---------------------------------------------------------------------------
def score(bm: pd.DataFrame, cfg: dict) -> dict:
    b = cfg["benchmark"]
    e = error_table(bm, "main").set_index("model")
    hi = bm.vix > b["high_vol_vix"]
    eh = error_table(bm, "main", hi).set_index("model")
    el = error_table(bm, "main", ~hi).set_index("model")
    r2 = vega_decomposition(bm.copy(), cfg)["r2_vega_times_vol_gap"]
    mae = {m: float(e.loc[m, "MAE"]) for m in MODELS}
    return {"days": int(e.loc["rv_252", "n"]), **{f"mae_{m}": v for m, v in mae.items()},
            "bias_rv_252": float(e.loc["rv_252", "bias"]),
            "mae_rv_252_hivix": float(eh.loc["rv_252", "MAE"]), "mae_rv_252_lovix": float(el.loc["rv_252", "MAE"]),
            "r2_vega": float(r2),
            "C1": bool(mae["iv_atm_1y"] < mae["paper_sigma"] < mae["rv_252"] < min(mae["rv_21"], mae["rv_63"])),
            "C2": bool(e.loc["rv_252", "bias"] < 0),
            "C3": bool(eh.loc["rv_252", "MAE"] > el.loc["rv_252", "MAE"]),
            "C4": bool(r2 > 0.8)}


def sensitivity() -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg0 = load_config()
    m = load_market()
    opt0 = pd.read_csv(OUT / "option_iv.csv", parse_dates=["date", "expiry"])
    bars = None
    rows, bench = [], {}
    for key, group, desc, change in VARIANTS:
        cfg = copy.deepcopy(cfg0)
        opt = opt0
        if "rebuild" in change:
            if bars is None:
                bars = load_bars(cfg0)
                if bars.attrs.get("contracts_missing", 0) == bars.attrs.get("contracts_total", 1):
                    raise SystemExit("Option bars are not cached in data/cache/massive; run python -m src.pull_week4 --bars")
            kw = dict(change["rebuild"])
            for k in ("min_price", "min_trades"):
                if k in kw:
                    cfg["benchmark"][k] = kw.pop(k)
            opt = build_option_table(cfg, write=False, bars=bars, **kw)
        cfg["benchmark"].update(change.get("cfg", {}))
        bm = benchmark(opt, m, cfg)
        s = score(bm, cfg)
        s["option_rows"] = len(opt)
        if key == "base":
            base_bm = bm
        elif key not in ("k093", "k100"):
            # the baseline scored on exactly this variant's days, to separate "different days" from "different prices"
            same = base_bm[bm.main_benchmark.reindex(base_bm.index).notna()]
            eb = error_table(same, "main").set_index("model")
            s["base_same_days_rv_252"] = float(eb.loc["rv_252", "MAE"])
            s["base_same_days_iv"] = float(eb.loc["iv_atm_1y", "MAE"])
        rows.append({"key": key, "group": group, "description": desc, **s})
        bench[key] = bm.main_benchmark
        print(f"  {key:8s} days {s['days']}  HV252 MAE {s['mae_rv_252']:.2f}  ATM IV {s['mae_iv_atm_1y']:.2f}  "
              f"R2 {s['r2_vega']:.2f} rows {s['option_rows']} C1-C4 {s['C1']} {s['C2']} {s['C3']} {s['C4']}", flush=True)
    res = pd.DataFrame(rows)
    bench = pd.DataFrame(bench)
    # how far each construction variant moves the benchmark itself (same contract only)
    for key in res.key:
        if key in ("k093", "k100"):
            continue
        d = (bench[key] - bench["base"]).dropna()
        i = res.index[res.key == key][0]
        res.loc[i, "shift_median_abs"] = float(d.abs().median())
        res.loc[i, "shift_p95_abs"] = float(d.abs().quantile(0.95))
        res.loc[i, "shift_mean"] = float(d.mean())
    return res, bench


# ---------------------------------------------------------------------------
# 3. Sentiment test
# ---------------------------------------------------------------------------
def sentiment(cfg: dict) -> tuple[pd.DataFrame, dict]:
    bm = pd.read_csv(OUT / "benchmark_daily.csv", index_col="date", parse_dates=True)
    bm["vix_prev"] = bm.vix.shift(1)
    d = bm.dropna(subset=["main_benchmark", "main_rv_252", "chooser_vega", "iv_atm_1y", "tone_5d", "vix_prev"]).copy()
    d["err"] = d.main_rv_252 - d.main_benchmark                       # HV 252 error, $
    d["gap"] = d.chooser_vega * (d.rv_252 - d.iv_atm_1y)                # volatility-gap effect, $
    d["tone_z"] = (d.tone_5d - d.tone_5d.mean()) / d.tone_5d.std()      # news tone, standard deviations
    d["vix_z"] = (d.vix_prev - d.vix_prev.mean()) / d.vix_prev.std()
    d["smile_err"] = d.main_iv_atm_1y - d.main_benchmark                # what is left with one market IV, $
    d["volgap_pts"] = (d.iv_atm_1y - d.rv_252) * 100                    # IV minus HV 252, vol points
    one = np.ones(len(d))
    specs = [
        ("m1", "HV 252 error", ["gap"]),
        ("m2", "HV 252 error", ["tone_z"]),
        ("m3", "HV 252 error", ["gap", "tone_z"]),
        ("m4", "HV 252 error", ["gap", "tone_z", "vix_z"]),
        ("m5", "Error left with one market IV (smile)", ["tone_z", "vix_z"]),
        ("m6", "IV minus HV 252 (vol points)", ["vix_z", "tone_z"]),
    ]
    target = {"HV 252 error": d.err, "Error left with one market IV (smile)": d.smile_err,
              "IV minus HV 252 (vol points)": d.volgap_pts}
    rows, fits = [], {}
    for key, y_name, xs in specs:
        X = np.column_stack([one] + [d[x].to_numpy() for x in xs])
        f = ols_nw(target[y_name].to_numpy(), X)
        fits[key] = f
        row = {"model": key, "target": y_name, "inputs": " + ".join(xs), "n": f["n"], "r2": f["r2"]}
        for j, x in enumerate(["const"] + xs):
            row[f"b_{x}"], row[f"t_{x}"], row[f"p_{x}"] = f["beta"][j], f["t"][j], f["p"][j]
        rows.append(row)
    tab = pd.DataFrame(rows)
    # tone thirds, before and after removing the volatility-gap effect
    third = pd.qcut(d.tone_5d, 3, labels=["most negative", "middle", "most positive"])
    resid = pd.Series(fits["m1"]["resid"], index=d.index)
    terc = pd.DataFrame({"raw_mae": d.err.abs().groupby(third, observed=True).mean(),
                         "resid_mae": resid.abs().groupby(third, observed=True).mean(),
                         "mean_gap_pts": d.volgap_pts.groupby(third, observed=True).mean(),
                         "n": d.err.groupby(third, observed=True).size()})
    corr = float(np.corrcoef(d.tone_z, d.gap)[0, 1])
    out = {"tab": tab, "terciles": terc, "corr_tone_gap": corr, "data": d}
    return tab, out


# ---------------------------------------------------------------------------
# Output: CSVs, LaTeX numbers, figures
# ---------------------------------------------------------------------------
def write_numbers(res: pd.DataFrame, bench: pd.DataFrame, sen: dict, boot: dict) -> None:
    L = ["% generated by src/week4_supplement.py - do not edit"]
    mac = lambda k, v: L.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    base = res.set_index("key").loc["base"]
    cons = res[~res.key.isin(["base", "k093", "k100"])]
    allv = res[res.key != "base"]
    mac("sNvar", f"{len(allv)}")
    mac("sNcons", f"{len(cons)}")
    mac("sAllHold", f"{int(allv[['C1', 'C2', 'C3', 'C4']].all(axis=1).sum())}")
    for c, letter in zip(("C1", "C2", "C3", "C4"), "ABCD"):
        mac(f"sHold{letter}", f"{int(allv[c].sum())}")
    mac("sMaeLo", money(cons.mae_rv_252.min()))
    mac("sMaeHi", money(cons.mae_rv_252.max()))
    mac("sIvLo", money(cons.mae_iv_atm_1y.min()))
    mac("sIvHi", money(cons.mae_iv_atm_1y.max()))
    mac("sBiasLo", money(cons.bias_rv_252.min()))
    mac("sBiasHi", money(cons.bias_rv_252.max()))
    mac("sShiftMed", money(cons.shift_median_abs.max()))
    big = cons.loc[cons.shift_median_abs.idxmax()]
    mac("sShiftBigName", tex(big.description))
    mac("sShiftBig", money(big.shift_median_abs))
    band = bench[cons.key.tolist() + ["base"]]
    width = (band.max(axis=1) - band.min(axis=1))[band.notna().sum(axis=1) >= 3]
    mac("sBandMed", money(width.median()))
    mac("sBandPct", f"{(width / bench.base).median() * 100:.1f}\\%")
    mac("sBandPninety", money(width.quantile(0.9)))
    for k, (lo, hi) in boot.items():
        mac(f"sCI{k}", f"{money(lo)}--{money(hi)}")
    mac("sBaseMAE", money(base.mae_rv_252))
    rows = []
    for r in res.itertuples():
        ok = " & ".join("\\checkmark" if getattr(r, c) else "$\\times$" for c in ("C1", "C2", "C3", "C4"))
        shift = "--" if pd.isna(getattr(r, "shift_median_abs", np.nan)) else f"{r.shift_median_abs:.2f}"
        same = getattr(r, "base_same_days_rv_252", np.nan)
        same = "" if pd.isna(same) else f" ({same:.2f})"
        rows.append(f"{r.description} & {r.days} & {shift} & {r.mae_iv_atm_1y:.2f} & {r.mae_paper_sigma:.2f} & "
                    f"{r.mae_rv_252:.2f}{same} & {r.mae_rv_21:.2f} & {r.bias_rv_252:+.2f} & "
                    f"{r.mae_rv_252_hivix:.2f}/{r.mae_rv_252_lovix:.2f} & {r.r2_vega:.2f} & {ok} \\\\")
    L.append("\\newcommand{\\sSensRows}{" + "\n".join(rows) + "}")
    # sentiment
    t = sen["tab"].set_index("model")
    mac("sCorr", f"{sen['corr_tone_gap']:+.2f}")
    mac("sRsqGap", f"{t.loc['m1', 'r2']:.2f}")
    mac("sRsqTone", f"{t.loc['m2', 'r2']:.2f}")
    mac("sRsqBoth", f"{t.loc['m3', 'r2']:.3f}")
    mac("sRsqGapThree", f"{t.loc['m1', 'r2']:.3f}")
    mac("sToneAlone", money(t.loc["m2", "b_tone_z"]))
    mac("sToneAloneP", f"{t.loc['m2', 'p_tone_z']:.2f}")
    mac("sToneBoth", money(t.loc["m3", "b_tone_z"]))
    mac("sToneBothT", f"{t.loc['m3', 't_tone_z']:.2f}")
    mac("sToneBothP", f"{t.loc['m3', 'p_tone_z']:.2f}")
    mac("sToneVix", money(t.loc["m4", "b_tone_z"]))
    mac("sToneVixP", f"{t.loc['m4', 'p_tone_z']:.2f}")
    mac("sToneSmile", money(t.loc["m5", "b_tone_z"]))
    mac("sToneSmileP", f"{t.loc['m5', 'p_tone_z']:.2f}")
    mac("sToneGap", f"{t.loc['m6', 'b_tone_z']:+.2f}")
    mac("sToneGapP", f"{t.loc['m6', 'p_tone_z']:.2f}")
    mac("sVixGap", f"{t.loc['m6', 'b_vix_z']:+.2f}")
    mac("sVixGapP", f"{t.loc['m6', 'p_vix_z']:.3f}")
    mac("sNsent", f"{int(t.loc['m1', 'n'])}")
    srows = []
    label = {"gap": "Vol-gap effect (\\$)", "tone_z": "News tone (+1 sd)", "vix_z": "VIX, day before (+1 sd)"}
    for r in sen["tab"].itertuples():
        xs = r.inputs.split(" + ")
        cells = []
        for x in ("gap", "tone_z", "vix_z"):
            if x in xs:
                b, tt = getattr(r, f"b_{x}"), getattr(r, f"t_{x}")
                cells.append(f"{b:+.2f} ({tt:+.1f})")
            else:
                cells.append("")
        srows.append(f"({r.model[1]}) & {r.target} & " + " & ".join(cells) + f" & {r.r2:.3f} \\\\")
    L.append("\\newcommand{\\sSentRows}{" + "\n".join(srows) + "}")
    tr = sen["terciles"]
    L.append("\\newcommand{\\sTercRows}{" + "\n".join(
        f"{idx} & {int(r.n)} & {r.mean_gap_pts:+.2f} & {r.raw_mae:.2f} & {r.resid_mae:.2f} \\\\"
        for idx, r in tr.iterrows()) + "}")
    (DOC / "supplement_numbers.tex").write_text("\n".join(L) + "\n")


def figures(res: pd.DataFrame, bench: pd.DataFrame, sen_d: pd.DataFrame, terc: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from .week1_figures import C, INK, INK2
    from . import week4_figures  # noqa: F401  (applies the Week 4 plot style)

    def save(fig, name, source):
        fig.text(0.01, 0.005, f"Source: {source}", fontsize=7.5, color=INK2, ha="left", va="bottom")
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.savefig(FIG / name, facecolor="white")
        plt.close(fig)

    # S1: benchmark band across construction variants
    cons = res[~res.key.isin(["base", "k093", "k100"])].key.tolist()
    band = bench[cons + ["base"]]
    ok = band.notna().sum(axis=1) >= 3
    lo, hi = band.min(axis=1).where(ok), band.max(axis=1).where(ok)
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    ax.fill_between(band.index, lo, hi, color=C[0], alpha=0.3, lw=0, label="Range across construction choices")
    ax.plot(bench.index, bench.base, color=INK, lw=1.2, label="Benchmark in the report")
    ax.set_ylabel("Chooser value, $")
    ax.set_title("How much the benchmark depends on how I build it")
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 4, 7, 10)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.legend(loc="upper left", fontsize=8)
    save(fig, "supp1_benchmark_band.png", f"supplement_benchmarks.csv; {len(cons)} construction variants")

    # S2: MAE of each model under each variant
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    ax.set_axisbelow(True)
    y = np.arange(len(res))[::-1]
    for m, col, lab in (("mae_iv_atm_1y", INK2, "One market IV"), ("mae_paper_sigma", C[4], "Fixed 28.2%"),
                        ("mae_rv_252", C[1], "HV 252 (paper)"), ("mae_rv_21", C[2], "HV 21")):
        ax.scatter(res[m], y, color=col, s=28, label=lab, zorder=3)
    ax.set_yticks(y, list(res.description), fontsize=7.2)  # "\\$" stays a literal dollar sign
    ax.set_xlabel("MAE vs benchmark, $")
    ax.set_title("Every construction choice keeps the same ranking")
    ax.set_xlim(0, 18)
    ax.legend(loc="lower right", fontsize=8)
    save(fig, "supp2_sensitivity_mae.png", "supplement_sensitivity.csv")

    # S3: news tone thirds, before and after removing the volatility-gap effect
    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    ax.set_axisbelow(True)
    x = np.arange(len(terc))
    ax.bar(x - 0.2, terc.raw_mae, 0.4, color=C[1], label="HV 252 error")
    ax.bar(x + 0.2, terc.resid_mae, 0.4, color=C[0], label="Error left after the volatility-gap effect")
    for i, (a, b) in enumerate(zip(terc.raw_mae, terc.resid_mae)):
        ax.text(i - 0.2, a, f"{a:.2f}", ha="center", va="bottom", fontsize=7.5, color=INK2)
        ax.text(i + 0.2, b, f"{b:.2f}", ha="center", va="bottom", fontsize=7.5, color=INK2)
    ax.set_xticks(x, [f"{i.capitalize()} news\n(n={int(n)})" for i, n in zip(terc.index, terc.n)], fontsize=8.5)
    ax.set_ylabel("MAE, $")
    ax.set_title("Once the volatility gap is removed, news tone explains little")
    ax.legend(loc="upper right", fontsize=8)
    save(fig, "supp3_sentiment_terciles.png", "supplement_sentiment.csv; tone = GDELT 5-day average, known the day before")


def main():
    ap = argparse.ArgumentParser(description="Week 4 supplement: sensitivity and sentiment tests")
    ap.add_argument("--figures", action="store_true", help="figures and numbers only, from saved CSVs")
    args = ap.parse_args()
    cfg = load_config()
    if args.figures:
        res = pd.read_csv(OUT / "supplement_sensitivity.csv")
        bench = pd.read_csv(OUT / "supplement_benchmarks.csv", index_col="date", parse_dates=True)
    else:
        res, bench = sensitivity()
        res.to_csv(OUT / "supplement_sensitivity.csv", index=False, float_format="%.6g")
        bench.rename_axis("date").to_csv(OUT / "supplement_benchmarks.csv", float_format="%.6g")
    tab, sen = sentiment(cfg)
    tab.drop(columns=[c for c in tab.columns if c.startswith("resid")], errors="ignore") \
       .to_csv(OUT / "supplement_sentiment.csv", index=False, float_format="%.6g")
    # sampling uncertainty of the headline numbers (baseline benchmark)
    bm = pd.read_csv(OUT / "benchmark_daily.csv", index_col="date", parse_dates=True).dropna(
        subset=["main_benchmark", "main_iv_atm_1y"])
    e_hv = (bm.main_rv_252 - bm.main_benchmark).to_numpy()
    e_iv = (bm.main_iv_atm_1y - bm.main_benchmark).to_numpy()
    hi = (bm.vix > cfg["benchmark"]["high_vol_vix"]).to_numpy()
    mae = lambda e: np.abs(e).mean()
    boot = {"HV": block_bootstrap(e_hv, mae), "IV": block_bootstrap(e_iv, mae),
            "Bias": block_bootstrap(e_hv, np.mean),
            "Gap": block_bootstrap(np.column_stack([e_hv, hi]),
                                   lambda a: np.abs(a[a[:, 1] == 1, 0]).mean() - np.abs(a[a[:, 1] == 0, 0]).mean()
                                   if (a[:, 1] == 1).any() else np.nan)}
    write_numbers(res, bench, sen, boot)
    (OUT / "supplement_results.json").write_text(json.dumps(
        {"bootstrap_95": boot, "corr_tone_gap": sen["corr_tone_gap"],
         "tone_terciles": sen["terciles"].reset_index().to_dict(orient="records")}, indent=2, default=str))
    FIG.mkdir(parents=True, exist_ok=True)
    figures(res, bench, sen["data"], sen["terciles"])
    print(sen["tab"][["model", "target", "inputs", "r2"] + [c for c in sen["tab"].columns if c.startswith(("b_tone", "p_tone"))]]
          .round(3).to_string(index=False))
    print(sen["terciles"].round(2).to_string())
    print("bootstrap 95%:", {k: (round(a, 2), round(b, 2)) for k, (a, b) in boot.items()})


if __name__ == "__main__":
    main()
