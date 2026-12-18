"""Week 4 figures: BSM baseline against the synthetic chooser benchmark.

Usage:  python -m src.week4_figures   (run after python -m src.week4_run)
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data_sources.config import ROOT
from .models.params import load_config
from .week4_run import load_market
from .week1_figures import C, GRID, INK, INK2  # same palette and style as Weeks 1-3

RES = ROOT / "data" / "processed" / "week4"
OUT = ROOT / "deliverables" / "week4" / "figures"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "font.size": 9.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titleweight": "bold", "axes.titlesize": 11, "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False,
    "lines.linewidth": 1.5, "lines.solid_capstyle": "round",
})
SHORT = {"rv_21": "HV 21d", "rv_63": "HV 63d", "rv_252": "HV 252d\n(paper)", "park_21": "Parkinson\n21d",
         "paper_sigma": "Fixed 28.2%\n(paper)", "iv_atm_1y": "One ATM IV\n(1-year)"}


def _save(fig, name, source):
    fig.text(0.01, 0.005, f"Source: {source}", fontsize=7.5, color=INK2, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / name, facecolor="white")
    plt.close(fig)


def _shade_high_vol(ax, bm, level):
    hi = (bm.vix > level).astype(int)
    starts = bm.index[(hi.diff() == 1) | ((hi == 1) & (np.arange(len(hi)) == 0))]
    ends = bm.index[(hi.diff() == -1)]
    for s in starts:
        e = ends[ends > s]
        ax.axvspan(s, e[0] if len(e) else bm.index[-1], color=C[3], alpha=0.25, lw=0)


def _dates(ax):
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 4, 7, 10)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))


def fig_prices(bm, cfg):
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    _shade_high_vol(ax, bm.attrs["mkt"], cfg["benchmark"]["high_vol_vix"])
    # gaps (days without a benchmark) are left blank, not joined
    ax.plot(bm.index, bm.main_benchmark, color=INK, lw=1.8, label="Synthetic benchmark (market IV for each leg)")
    ax.plot(bm.index, bm.main_rv_252.where(bm.main_benchmark.notna()), color=C[1],
            label="BSM with HV 252-day (the paper's method)")
    ax.plot(bm.index, bm.main_rv_21.where(bm.main_benchmark.notna()), color=C[2], lw=1.0, alpha=0.9,
            label="BSM with HV 21-day")
    ax.set_ylabel("Chooser value, $")
    ax.set_title("Daily chooser value: market benchmark vs BSM with historical volatility")
    _dates(ax)
    ax.set_ylim(top=bm.main_rv_21.where(bm.main_benchmark.notna()).max() * 1.22)
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    _save(fig, "fig1_benchmark_vs_bsm.png", "benchmark_daily.csv; K = 0.957 x spot, T1 = 6 months, T2 = 1 year; "
          "shaded: VIX > 25")


def fig_vols(bm, cfg):
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    _shade_high_vol(ax, bm.attrs["mkt"], cfg["benchmark"]["high_vol_vix"])
    ax.plot(bm.index, bm.iv_atm_1y * 100, color=INK, lw=1.8, label="Implied vol, at the money, 1 year (market)")
    mk = bm.attrs["mkt"]  # every trading day, including days without a benchmark
    ax.plot(mk.index, mk.rv_252 * 100, color=C[1], label="HV 252-day")
    ax.plot(mk.index, mk.rv_63 * 100, color=C[0], lw=1.0, label="HV 63-day")
    ax.plot(mk.index, mk.rv_21 * 100, color=C[2], lw=1.0, alpha=0.9, label="HV 21-day")
    ax.set_ylabel("Volatility, % per year")
    ax.set_title("Short-window HV overshoots in a crash; 1-year implied vol moves less and peaks earlier")
    _dates(ax)
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    _save(fig, "fig2_implied_vs_historical_vol.png", "benchmark_daily.csv; shaded: VIX > 25")


def fig_errors(err):
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    ax.set_axisbelow(True)
    x = np.arange(len(err))
    ax.bar(x - 0.2, err.MAE, 0.4, color=C[0], label="MAE")
    ax.bar(x + 0.2, err.RMSE, 0.4, color=C[1], label="RMSE")
    for i, (a, b) in enumerate(zip(err.MAE, err.RMSE)):
        ax.text(i - 0.2, a, f"{a:.2f}", ha="center", va="bottom", fontsize=7.5, color=INK2)
        ax.text(i + 0.2, b, f"{b:.2f}", ha="center", va="bottom", fontsize=7.5, color=INK2)
    ax.set_xticks(x, [SHORT[m] for m in err.model], fontsize=8.5)
    ax.set_ylabel("Error vs benchmark, $")
    ax.set_title("BSM baseline errors by volatility input (main contract)")
    ax.legend(loc="upper left", fontsize=8)
    _save(fig, "fig3_error_by_model.png", "error_metrics_main.csv")


def fig_regimes(reg):
    regimes = list(reg.regime.unique())
    models = ["rv_252", "rv_21", "iv_atm_1y"]
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    ax.set_axisbelow(True)
    x = np.arange(len(regimes))
    for j, (mname, col) in enumerate(zip(models, (C[1], C[2], INK2))):
        vals = [reg[(reg.regime == r) & (reg.model == mname)].MAE.iloc[0] for r in regimes]
        ax.bar(x + (j - 1) * 0.27, vals, 0.27, color=col, label=SHORT[mname].replace("\n", " "))
    ns = [int(reg[(reg.regime == r) & (reg.model == "rv_252")].n.iloc[0]) for r in regimes]
    short = {"all days": "All days", "VIX <= 25": "VIX \u2264 25", "VIX > 25": "VIX > 25",
             "April 2025 sell-off": "April 2025\nsell-off", "news tone: most negative third": "Most negative\nnews (1/3)",
             "news tone: middle third": "Middle\nnews (1/3)", "news tone: most positive third": "Most positive\nnews (1/3)"}
    ax.set_xticks(x, [f"{short.get(r, r)}\n(n={n})" for r, n in zip(regimes, ns)], fontsize=7.5)
    ax.set_ylabel("MAE vs benchmark, $")
    ax.set_title("Where the baseline fails: errors by market regime and news tone")
    ax.legend(loc="upper right", fontsize=8)
    _save(fig, "fig4_error_by_regime.png", "error_metrics_by_regime.csv; tone = GDELT 5-day average, known the day before")


def fig_vega(bm):
    d = bm.dropna(subset=["main_benchmark", "chooser_vega", "iv_atm_1y"])
    gap = (d.rv_252 - d.iv_atm_1y) * 100
    err = d.main_rv_252 - d.main_benchmark
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    sc = ax.scatter(gap, err, c=d.vix, cmap="viridis", s=9, alpha=0.8)
    xs = np.linspace(gap.min(), gap.max(), 50)
    ax.plot(xs, d.chooser_vega.mean() / 100 * xs, color=INK, lw=1, ls="--",
            label=f"vega x vol gap (average vega ${d.chooser_vega.mean() / 100:.2f} per vol point)")
    ax.axhline(0, color=INK2, lw=0.6)
    ax.axvline(0, color=INK2, lw=0.6)
    ax.set_xlabel("HV 252-day minus 1-year ATM implied vol, vol points")
    ax.set_ylabel("BSM (HV 252) minus benchmark, $")
    ax.set_title("The baseline's error is mostly a volatility error")
    fig.colorbar(sc, ax=ax, label="VIX")
    ax.legend(loc="upper left", fontsize=8)
    _save(fig, "fig5_error_vs_vol_gap.png", "benchmark_daily.csv")


def fig_smile(opt, bm):
    """IV against moneyness for the expiry nearest 6 months, on a calm day and a stress day."""
    have = bm.dropna(subset=["main_benchmark"])
    calm, stress = have.vix.idxmin(), have.vix.idxmax()
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    for d, col in ((calm, C[0]), (stress, C[3])):
        day = opt[opt.date == d]
        if day.empty:
            continue
        e = day.groupby("expiry").tenor.first().sub(0.5).abs().idxmin()
        g = day[day.expiry == e]
        g = g[np.where(g.is_call, g.strike >= g.spot, g.strike < g.spot)].sort_values("strike")
        ax.plot(g.moneyness, g.iv * 100, "o-", color=col, ms=4,
                label=f"{d:%d %b %Y} (VIX {bm.vix.loc[d]:.0f}), expiry {e:%b %Y}")
    ax.axvline(0.957, color=INK2, lw=0.8, ls=":")
    ax.text(0.957, ax.get_ylim()[1], " chooser strike", fontsize=7.5, color=INK2, va="top")
    ax.set_xlabel("Strike / spot")
    ax.set_ylabel("Implied volatility, %")
    ax.set_title("The market uses a different volatility for each strike (the smile)")
    ax.legend(loc="upper right", fontsize=8)
    _save(fig, "fig6_iv_smile.png", "option_iv.csv; out-of-the-money options")


def fig_listed(listed):
    g = listed[listed.group == "mny_bucket"]
    t = listed[listed.group == "tenor_bucket"]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.4), sharey=True)
    for ax, d, title in ((axes[0], g, "by strike / spot"), (axes[1], t, "by time to expiry")):
        ax.set_axisbelow(True)
        x = np.arange(len(d))
        ax.bar(x - 0.2, d.MAE, 0.4, color=C[0], label="MAE")
        ax.bar(x + 0.2, d.bias, 0.4, color=C[3], label="Bias (model minus market)")
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_xticks(x, [f"{lv}\n(n={n:,})" for lv, n in zip(d.level, d.n)], fontsize=7.5)
        ax.set_title(f"Listed JPM options, {title}", fontsize=10)
    axes[0].set_ylabel("$ per option")
    axes[1].legend(loc="upper left", fontsize=8)
    _save(fig, "fig7_listed_option_errors.png", "listed_option_errors.csv; BSM European, HV 252-day, vs closing trade")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    b = cfg["benchmark"]
    mkt = load_market().loc[b["eval_start"]:b["eval_end"]]
    bm = pd.read_csv(RES / "benchmark_daily.csv", index_col="date", parse_dates=True).reindex(mkt.index)
    bm.attrs["mkt"] = mkt
    opt = pd.read_csv(RES / "option_iv.csv", parse_dates=["date", "expiry"])
    fig_prices(bm, cfg)
    fig_vols(bm, cfg)
    fig_errors(pd.read_csv(RES / "error_metrics_main.csv"))
    fig_regimes(pd.read_csv(RES / "error_metrics_by_regime.csv"))
    fig_vega(bm)
    fig_smile(opt, bm)
    fig_listed(pd.read_csv(RES / "listed_option_errors.csv"))
    print(f"Wrote 7 figures to {OUT}")


if __name__ == "__main__":
    main()
