"""Week 3 figures: BSM chooser replication and parameter combinations.

Usage:  python -m src.week3_figures   (run after python -m src.week3_run)
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import norm

from .data_sources.config import ROOT
from .models.params import load_config, paper_inputs
from .week1_figures import C, GRID, INK, INK2  # same palette and style as Weeks 1-2

RES = ROOT / "data" / "processed" / "week3"
REF = ROOT / "data" / "reference"
OUT = ROOT / "deliverables" / "week3" / "figures"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "font.size": 9.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titleweight": "bold", "axes.titlesize": 11, "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False,
    "lines.linewidth": 1.5, "lines.solid_capstyle": "round",
})


def _save(fig, name, source):
    fig.text(0.01, 0.005, f"Source: {source}", fontsize=7.5, color=INK2, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / name, facecolor="white")
    plt.close(fig)


def fig_convergence(conv, exact):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for anti, col, lab, dx in ((False, C[1], "Plain simulation", 0.97), (True, C[0], "With antithetic pairs", 1.03)):
        g = conv[conv.antithetic == anti]
        ax.errorbar(g.n_paths * dx, g.value, yerr=1.96 * g.se, fmt="o", ms=4.5, color=col, capsize=3, lw=1.2,
                    label=f"{lab} (95% interval)")
    ax.axhline(exact, color=INK, lw=1.0, ls="--", label=f"Closed form (Rubinstein) ${exact:.2f}")
    ax.set_xscale("log")
    ax.set_xlabel("Number of simulated paths")
    ax.set_ylabel("Chooser value, $")
    ax.set_title("Simulation converges to the closed-form price (paper inputs)")
    ax.legend(loc="upper right", fontsize=8)
    _save(fig, "fig1_mc_convergence.png", "mc_convergence.csv; seed 20210823")


def fig_paper_simulation(f2, cfg):
    p = paper_inputs(cfg)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.hist(f2.s_T2, bins=60, density=True, color=C[0], alpha=0.55, edgecolor="white", linewidth=0.4,
            label=f"Paper's simulated prices at T2 ({len(f2):,}, read from its Figure 2)")
    x = np.linspace(40, 420, 600)
    m = np.log(p.spot) + (p.rate - p.div_yield - 0.5 * p.sigma**2) * p.expiry
    s = p.sigma * np.sqrt(p.expiry)
    ax.plot(x, norm.pdf(np.log(x), m, s) / x, color=C[1], lw=2, label="BSM lognormal, Table 2 inputs (sigma 28.2%)")
    ax.axvline(p.strike, color=INK2, lw=0.9, ls=":")
    ax.text(p.strike + 3, ax.get_ylim()[1] * 0.92, "K = $150", fontsize=8.5, color=INK2)
    ax.set_xlabel("JPM price at expiry T2 = 1 year, $")
    ax.set_ylabel("Density")
    ax.set_title("The paper's simulated prices match the BSM distribution")
    ax.legend(loc="upper right", fontsize=8)
    _save(fig, "fig2_paper_simulation.png", "Huang et al. (2021) Figure 2, digitized from the PDF vector paths")


def fig_paper_curves(comp):
    titles = {"fig3": ("Paper Fig. 3: volatility", "Volatility sigma", 100, "%"),
              "fig4": ("Paper Fig. 4: strike", "Strike K, $", 1, ""),
              "fig5": ("Paper Fig. 5: risk-free rate", "Risk-free rate r", 100, "%"),
              "fig6": ("Paper Fig. 6: dividend yield", "Dividend yield q", 100, "%")}
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.0))
    for ax, (f, (t, xl, mult, unit)) in zip(axes.flat, titles.items()):
        g = comp[comp.figure == f]
        for series, col in (("call", C[1]), ("put", C[0])):
            h = g[g.series == series].sort_values("x")
            ax.plot(h.x * mult, h.model, color=col, lw=1.6, label=f"My BSM {series}")
            ax.scatter(h.x[::3] * mult, h.value[::3], s=10, color=col, alpha=0.55, edgecolor="none",
                       label=f"Paper {series} (every 3rd point)")
        ax.set_title(t, fontsize=10)
        ax.set_xlabel(xl + (f", {unit}" if unit else ""))
        ax.set_ylabel("Option value, $")
    axes[0, 0].legend(loc="upper left", fontsize=7.5)
    _save(fig, "fig3_paper_sensitivity_curves.png",
          "paper curves digitized from Huang et al. (2021) Figs. 3-6; my lines: 1-year European BSM at Table 2 inputs")


def fig_grid(grid):
    cfg = load_config()
    g = grid[(grid.choice_date == 0.5) & (grid.strike == 150.0) & (grid.div_yield_source == "div_yield")]
    piv = g.pivot(index="sigma_source", columns="rate_source", values="chooser")
    srows = cfg["grid"]["sigma_sources"]
    rcols = cfg["grid"]["rate_sources"]
    piv = piv.loc[srows, rcols]
    sig = g.drop_duplicates("sigma_source").set_index("sigma_source").sigma
    rat = g.drop_duplicates("rate_source").set_index("rate_source").rate
    cmap = LinearSegmentedColormap.from_list("seq", ["#f0efec", "#2a78d6"])
    fig, ax = plt.subplots(figsize=(8, 3.9))
    im = ax.imshow(piv.to_numpy(), cmap=cmap, aspect="auto")
    names = {"paper": "Paper", "rv_252": "252-day", "rv_63": "63-day", "rv_21": "21-day", "park_21": "Parkinson 21-day",
             "r_1y": "1y, prev. day", "DTB3": "3m bill", "DGS6MO": "6m", "DGS1": "1y, same day", "DGS2": "2y"}
    ax.set_yticks(range(len(srows)), [f"{names[s]} ({100 * sig[s]:.1f}%)" for s in srows])
    ax.set_xticks(range(len(rcols)), [f"{names[r]}\n{100 * rat[r]:.2f}%" for r in rcols], fontsize=8)
    vmax = piv.to_numpy().max()
    for i in range(len(srows)):
        for j in range(len(rcols)):
            v = piv.iat[i, j]
            ax.text(j, i, f"${v:.2f}", ha="center", va="center", fontsize=8.2,
                    color="white" if v > 0.75 * vmax else INK)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_ylabel("Volatility input")
    ax.set_xlabel("Risk-free rate input")
    ax.set_title("Chooser value by volatility and rate input")
    _save(fig, "fig4_parameter_grid.png", "parameter_grid.csv; inputs on 2021-08-23; K = $150, T1 = 0.5 y, q = 2.30% (my data)")


def fig_choice_date(t1s):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for name, col, lab in (("paper", C[1], "Paper inputs"), ("data", C[0], "My data inputs")):
        g = t1s[t1s.inputs == name]
        ax.plot(g.choice_date, g.chooser, color=col, lw=2, label=f"{lab}: chooser value")
        ax.axhline(g.upper_bound_C_plus_P.iat[0], color=col, lw=0.9, ls="--")
        ax.axhline(g.lower_bound_max_CP.iat[0], color=col, lw=0.9, ls=":")
        v = g.loc[np.isclose(g.choice_date, 0.5), "chooser"].iat[0]
        ax.scatter([0.5], [v], s=28, color=col, edgecolor="white", linewidth=1, zorder=4)
        ax.annotate(f"${v:.2f}", (0.5, v), textcoords="offset points", xytext=(8, -14) if name == "data" else (-48, 6),
                    fontsize=8.5, color=col)
    ax.text(0.01, t1s.upper_bound_C_plus_P.max() + 0.3, "dashed: call + put (straddle), the value if T1 = T2",
            fontsize=8, color=INK2)
    ax.text(0.99, t1s.lower_bound_max_CP.min() - 0.6, "dotted: the call alone, the value if T1 = 0",
            fontsize=8, color=INK2, ha="right", va="top")
    ax.set_xlabel("Choice date T1, years (expiry T2 = 1 year)")
    ax.set_ylabel("Value, $")
    ax.set_ylim(t1s.lower_bound_max_CP.min() - 2.5, t1s.upper_bound_C_plus_P.max() + 1.5)
    ax.set_title("A later choice date makes the chooser worth more")
    ax.legend(loc="center right", fontsize=8)
    _save(fig, "fig5_choice_date.png", "choice_date_sweep.csv")


def fig_rolling(roll):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(roll.index, roll.chooser_pct_spot * 100, color=C[0], lw=1.4, label="Chooser (T1 = 0.5 y)")
    ax.plot(roll.index, roll.call_pct_spot * 100, color=C[1], lw=1.1, label="European call only")
    t = pd.Timestamp("2021-08-23")
    v = roll.loc[t, "chooser_pct_spot"] * 100
    ax.scatter([t], [v], s=30, color=INK, zorder=4)
    ax.annotate(f"23 Aug 2021: {v:.1f}% of spot", (t, v), textcoords="offset points", xytext=(14, 34), fontsize=8.5, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7))
    ax.set_ylabel("Value, % of JPM price")
    ax.set_title("1-year chooser priced every day from the Week 2 features")
    ax.legend(loc="upper right", fontsize=8)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    _save(fig, "fig6_rolling_value.png",
          "rolling_chooser_daily.csv; inputs rv_252, r_1y, div_yield; strike at the paper's moneyness (95.7% of spot)")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    res = json.loads((RES / "week3_results.json").read_text())
    fig_convergence(pd.read_csv(RES / "mc_convergence.csv"), res["benchmarks"]["paper"]["closed_form"])
    fig_paper_simulation(pd.read_csv(REF / "paper_fig2_simulated.csv"), cfg)
    fig_paper_curves(pd.read_csv(RES / "paper_figure_comparison.csv"))
    fig_grid(pd.read_csv(RES / "parameter_grid.csv"))
    fig_choice_date(pd.read_csv(RES / "choice_date_sweep.csv"))
    fig_rolling(pd.read_csv(RES / "rolling_chooser_daily.csv", index_col="date", parse_dates=True))
    print("Week 3 figures written to", OUT)


if __name__ == "__main__":
    main()
