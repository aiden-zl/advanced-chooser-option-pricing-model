"""Week 3: price the paper's chooser option, try parameter combinations, validate.

Reads config/bsm_params.toml, the Week 2 feature dataset and the paper reference CSVs
in data/reference/. Writes result tables to data/processed/week3/ and the numbers
used in the lab report to deliverables/week3/week3_numbers.tex.

Usage:  python -m src.week3_run            # run, validate, write outputs
        python -m src.week3_run --check    # run and validate only
"""

from __future__ import annotations

import argparse
import itertools
import json

import numpy as np
import pandas as pd
from scipy import stats

from .data_sources.config import RAW_DIR, ROOT
from .models import bsm
from .models.params import (data_inputs, grid_candidates, load_config, load_features, paper_inputs, sweep,
                            valuation_date)

OUT = ROOT / "data" / "processed" / "week3"
DOC = ROOT / "deliverables" / "week3"
REF = ROOT / "data" / "reference"


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------
def benchmarks(cfg) -> dict:
    sim = cfg["simulation"]
    out = {}
    for name, inp in (("paper", paper_inputs(cfg)), ("data", data_inputs(cfg))):
        res = bsm.price_all(inp, n_paths=sim["n_paths"], seed=sim["seed"], antithetic=sim["antithetic"])
        out[name] = {"inputs": inp.as_kwargs(), **res}
    return out


def convergence(cfg) -> pd.DataFrame:
    """Monte Carlo estimate and 95% interval as the number of paths grows (paper inputs)."""
    inp, sim = paper_inputs(cfg), cfg["simulation"]
    exact = float(bsm.chooser_closed_form(**inp.as_kwargs()))
    rows = []
    for n in sim["convergence_paths"]:
        for anti in (False, True):
            r = bsm.chooser_monte_carlo(**inp.as_kwargs(), n_paths=n, seed=sim["seed"], antithetic=anti)
            rows.append({"n_paths": n, "antithetic": anti, "value": r["value"], "se": r["se"],
                         "lo95": r["ci95"][0], "hi95": r["ci95"][1], "error": r["value"] - exact,
                         "z": (r["value"] - exact) / r["se"]})
    return pd.DataFrame(rows)


def factorial_grid(cfg) -> pd.DataFrame:
    """Every combination of the grid lists, priced with the closed form."""
    cand, g = grid_candidates(cfg), cfg["grid"]
    c, S0 = cfg["contract"], data_inputs(cfg).spot
    rows = []
    for (ss, sv), (rs, rv), (qs, qv), T1, K in itertools.product(
            cand["sigma"].items(), cand["rate"].items(), cand["div_yield"].items(), g["choice_dates"], g["strikes"]):
        kw = dict(spot=S0, strike=K, choice_date=T1, expiry=c["expiry"], rate=rv, div_yield=qv, sigma=sv)
        call, put = bsm.bs_call_put(S0, K, c["expiry"], rv, qv, sv)
        rows.append({"sigma_source": ss, "sigma": sv, "rate_source": rs, "rate": rv, "div_yield_source": qs,
                     "div_yield": qv, "choice_date": T1, "strike": K,
                     "chooser": float(bsm.chooser_closed_form(**kw)),
                     "chooser_quadrature": bsm.chooser_quadrature(**kw),
                     "chooser_paper_rule": bsm.chooser_quadrature(**kw, rule="paper"),
                     "call_T2": call, "put_T2": put})
    return pd.DataFrame(rows)


def main_effects(grid: pd.DataFrame) -> pd.DataFrame:
    """For each input, the spread of the average chooser value across its levels."""
    rows = []
    for col in ("sigma_source", "rate_source", "div_yield_source", "choice_date", "strike"):
        m = grid.groupby(col)["chooser"].mean()
        rows.append({"input": col, "levels": len(m), "lowest_mean": m.min(), "highest_mean": m.max(),
                     "spread": m.max() - m.min()})
    return pd.DataFrame(rows).sort_values("spread", ascending=False).reset_index(drop=True)


def swap_table(cfg) -> pd.DataFrame:
    """Start from the paper's inputs and replace one input at a time with my data value."""
    p, d = paper_inputs(cfg), data_inputs(cfg)
    base = float(bsm.chooser_closed_form(**p.as_kwargs()))
    rows = [{"change": "None (paper inputs)", "paper": None, "data": None, "value": base, "diff": 0.0}]
    for field, label in (("spot", "Spot price S0"), ("sigma", "Volatility sigma"), ("rate", "Risk-free rate r"),
                         ("div_yield", "Dividend yield q")):
        v = float(bsm.chooser_closed_form(**p.replace(**{field: getattr(d, field)}).as_kwargs()))
        rows.append({"change": label, "paper": getattr(p, field), "data": getattr(d, field), "value": v,
                     "diff": v - base})
    v = float(bsm.chooser_closed_form(**d.as_kwargs()))
    rows.append({"change": "All four (my data inputs)", "paper": None, "data": None, "value": v, "diff": v - base})
    # Week 1 used the same-day DGS1 (0.07%); show it for continuity
    v07 = float(bsm.chooser_closed_form(**d.replace(rate=0.0007).as_kwargs()))
    rows.append({"change": "My data, same-day DGS1 (0.07%)", "paper": None, "data": 0.0007, "value": v07,
                 "diff": v07 - base})
    return pd.DataFrame(rows)


def choice_date_sweep(cfg) -> pd.DataFrame:
    rows = []
    for name, inp in (("paper", paper_inputs(cfg)), ("data", data_inputs(cfg))):
        lo, hi = bsm.chooser_bounds(**inp.as_kwargs())
        for T1 in sweep("choice_date", cfg):
            kw = inp.replace(choice_date=float(T1)).as_kwargs()
            rows.append({"inputs": name, "choice_date": float(T1), "chooser": float(bsm.chooser_closed_form(**kw)),
                         "lower_bound_max_CP": lo, "upper_bound_C_plus_P": hi})
    return pd.DataFrame(rows)


def one_at_a_time(cfg) -> pd.DataFrame:
    """The paper's Figures 3-6 sweeps, plus the chooser, at the paper's Table 2 inputs."""
    p = paper_inputs(cfg)
    rows = []
    for var, name in (("sigma", "sigma"), ("strike", "strike"), ("rate", "rate"), ("div_yield", "div_yield")):
        for x in sweep(name, cfg):
            inp = p.replace(**{var: float(x)})
            call, put = bsm.bs_call_put(inp.spot, inp.strike, inp.expiry, inp.rate, inp.div_yield, inp.sigma)
            rows.append({"variable": var, "x": float(x), "call_T2": call, "put_T2": put,
                         "chooser": float(bsm.chooser_closed_form(**inp.as_kwargs()))})
    return pd.DataFrame(rows)


def paper_figure_comparison(cfg, oat: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Paper's Figures 3-6 (digitized) against my European call and put at Table 2 inputs."""
    fig = pd.read_csv(REF / "paper_figs3to6_digitized.csv")
    mine = oat.melt(id_vars=["variable", "x"], value_vars=["call_T2", "put_T2"], var_name="series",
                    value_name="model")
    mine["series"] = mine.series.str.replace("_T2", "")
    mine["x"] = mine.x.round(6)
    m = fig.merge(mine, on=["variable", "series", "x"], how="left", validate="one_to_one")
    m["error"] = m.value - m.model
    p = paper_inputs(cfg)
    base_x = {"sigma": p.sigma, "strike": p.strike, "rate": p.rate, "div_yield": p.div_yield}
    rows = []
    for (f, var), g in m.groupby(["figure", "variable"]):
        call, put = g[g.series == "call"].set_index("x"), g[g.series == "put"].set_index("x")
        xb = call.index[np.argmin(np.abs(call.index - base_x[var]))]
        slope_paper = np.sign(np.polyfit(call.index, call.value, 1)[0]), np.sign(np.polyfit(put.index, put.value, 1)[0])
        slope_model = np.sign(np.polyfit(call.index, call.model, 1)[0]), np.sign(np.polyfit(put.index, put.model, 1)[0])
        rows.append({"figure": f, "variable": var, "n_points": len(g),
                     "mae_call": call.error.abs().mean(), "mae_put": put.error.abs().mean(),
                     "max_abs_error": g.error.abs().max(),
                     "base_x": float(xb), "paper_call_at_base": call.value[xb], "paper_put_at_base": put.value[xb],
                     "paper_parity_gap_at_base": call.value[xb] - put.value[xb],
                     "model_parity_gap_at_base": call.model[xb] - put.model[xb],
                     "directions_match": bool(slope_paper == slope_model)})
    return m, pd.DataFrame(rows)


def table3_checks(cfg) -> pd.DataFrame:
    p = paper_inputs(cfg)
    t = pd.read_csv(REF / "paper_table3.csv")
    tau = p.expiry - p.choice_date
    t["payoff_recomputed"] = np.where(t.choice == "CALL", np.maximum(t.s_T2 - p.strike, 0), np.maximum(p.strike - t.s_T2, 0))
    t["payoff_ok"] = (t.payoff - t.payoff_recomputed).abs() < 0.006
    t["paper_rule_choice"] = np.where(t.s_T1 > p.strike, "CALL", "PUT")
    t["optimal_rule_choice"] = np.where(t.s_T1 > bsm.switch_price(p.strike, p.choice_date, p.expiry, p.rate, p.div_yield),
                                        "CALL", "PUT")
    t["z1"] = bsm.implied_normals(p.spot, t.s_T1, p.choice_date, p.rate, p.div_yield, p.sigma)
    t["z2"] = bsm.implied_normals(t.s_T1, t.s_T2, tau, p.rate, p.div_yield, p.sigma)
    return t


def fig2_checks(cfg) -> dict:
    """Is the paper's own simulation (Figure 2, 2,500 T2 prices) consistent with its inputs?"""
    p = paper_inputs(cfg)
    f2 = pd.read_csv(REF / "paper_fig2_simulated.csv")
    t3 = pd.read_csv(REF / "paper_table3.csv")
    lr = np.log(f2.s_T2 / p.spot)
    n = len(lr)
    sd = lr.std(ddof=1)
    se_mean = sd / np.sqrt(n)
    mean_rq = (p.rate - p.div_yield - 0.5 * p.sigma**2) * p.expiry
    mean_r = (p.rate - 0.5 * p.sigma**2) * p.expiry
    ks = stats.kstest((lr - mean_rq) / p.sigma, "norm")
    disc = np.exp(-p.rate * p.expiry)
    call, put = bsm.bs_call_put(p.spot, p.strike, p.expiry, p.rate, p.div_yield, p.sigma)
    paper_call = disc * np.maximum(f2.s_T2 - p.strike, 0)
    paper_put = disc * np.maximum(p.strike - f2.s_T2, 0)
    return {
        "n_points": n,
        "first10_vs_table3_max_abs_diff": float((f2.s_T2.head(10).values - t3.s_T2.values).__abs__().max()),
        "payoff_marker_max_abs_diff": float(max((f2.call_payoff - np.maximum(f2.s_T2 - p.strike, 0)).abs().max(),
                                                (f2.put_payoff - np.maximum(p.strike - f2.s_T2, 0)).abs().max())),
        "logret_mean": float(lr.mean()), "logret_mean_se": float(se_mean),
        "logret_sd": float(sd), "logret_sd_se": float(sd / np.sqrt(2 * (n - 1))),
        "expected_mean_drift_r_minus_q": mean_rq, "expected_mean_drift_r_only": mean_r,
        "z_drift_r_minus_q": float((lr.mean() - mean_rq) / se_mean),
        "z_drift_r_only": float((lr.mean() - mean_r) / se_mean),
        "z_sd": float((sd - p.sigma) / (sd / np.sqrt(2 * (n - 1)))),
        "ks_stat": float(ks.statistic), "ks_pvalue": float(ks.pvalue),
        "paper_paths_call": float(paper_call.mean()), "paper_paths_call_se": float(paper_call.std(ddof=1) / np.sqrt(n)),
        "paper_paths_put": float(paper_put.mean()), "paper_paths_put_se": float(paper_put.std(ddof=1) / np.sqrt(n)),
        "closed_form_call": call, "closed_form_put": put,
    }


def realised_outcome(cfg) -> dict:
    """What the 23 Aug 2021 contract would actually have paid, using JPM's real prices."""
    p = paper_inputs(cfg)
    jpm = pd.read_csv(RAW_DIR / "yahoo_jpm_daily.csv", index_col="date", parse_dates=True)["close"]
    t0 = valuation_date(cfg)
    d1 = t0 + pd.DateOffset(months=6)
    d2 = t0 + pd.DateOffset(years=1)
    s1d, s2d = jpm.loc[:d1].index[-1], jpm.loc[:d2].index[-1]
    s1, s2 = float(jpm.loc[s1d]), float(jpm.loc[s2d])
    k_switch = float(bsm.switch_price(p.strike, p.choice_date, p.expiry, p.rate, p.div_yield))
    choose_call = s1 > k_switch
    payoff = max(s2 - p.strike, 0) if choose_call else max(p.strike - s2, 0)
    return {"choice_day": str(s1d.date()), "s_T1": s1, "switch_price": k_switch, "choice": "CALL" if choose_call else "PUT",
            "expiry_day": str(s2d.date()), "s_T2": s2, "payoff": float(payoff),
            "premium_paper_inputs": float(bsm.chooser_closed_form(**p.as_kwargs()))}


def rolling_values(cfg) -> pd.DataFrame:
    """A 1-year chooser priced every trading day from point-in-time Week 2 features.

    Strike is set at the paper's moneyness (150 / 156.70 of spot) so values are comparable
    across years; values are reported as a percentage of spot.
    """
    f = load_features()
    c, d = cfg["contract"], cfg["inputs"]["data"]
    m = c["strike"] / cfg["inputs"]["paper"]["spot"]
    S, sig, r, q = (f[d[k]].to_numpy(float) for k in ("spot", "sigma", "rate", "div_yield"))
    S = np.round(S, 2)  # float32 close -> cents
    K = m * S
    v = bsm.chooser_closed_form(S, K, c["choice_date"], c["expiry"], r, q, sig)
    call, put = bsm.bs_call_put(S, K, c["expiry"], r, q, sig)
    return pd.DataFrame({"close": S, "strike": K, "sigma": sig, "rate": r, "div_yield": q, "chooser": v,
                         "call_T2": call, "put_T2": put, "chooser_pct_spot": v / S, "call_pct_spot": call / S},
                        index=f.index)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def validate(cfg, bench, conv, grid, sw, t1s, comp_summary, t3, f2) -> dict:
    checks = []

    def add(name, ok, detail):
        checks.append({"check": name, "passed": bool(ok), "detail": detail})

    c = cfg["contract"]
    add("Config: K = $150, T1 = 0.5 y, T2 = 1 y (brief and paper)",
        (c["strike"], c["choice_date"], c["expiry"]) == (150.0, 0.5, 1.0), f"K={c['strike']}, T1={c['choice_date']}, T2={c['expiry']}")
    d = bench["data"]["inputs"]
    ok = abs(d["spot"] - 156.70) < 0.005 and abs(d["sigma"] - 0.2722) < 5e-5 and abs(d["div_yield"] - 0.0230) < 5e-5 \
        and abs(d["rate"] - 0.0006) < 1e-9
    add("Data inputs equal the Week 2 features on 2021-08-23", ok,
        f"S0={d['spot']:.2f}, sigma={d['sigma']:.4f}, q={d['div_yield']:.4f}, r={d['rate']:.4f}")
    p = bench["paper"]
    add("Paper inputs reproduce the Week 1 value ($29.13)", round(p["closed_form"], 2) == 29.13, f"{p['closed_form']:.4f}")
    gap = float((grid.chooser - grid.chooser_quadrature).abs().max())
    add("Closed form = numerical integration on all grid points", gap < 1e-8, f"max gap {gap:.1e} over {len(grid)} points")
    for name in ("paper", "data"):
        b = bench[name]
        z = (b["mc"]["value"] - b["closed_form"]) / b["mc"]["se"]
        add(f"Simulation within 3 standard errors of closed form ({name} inputs)", abs(z) < 3,
            f"{b['mc']['value']:.3f} vs {b['closed_form']:.3f}, z = {z:+.2f}")
    zc = conv["z"].abs().max()
    add("Every convergence run within 3 standard errors", zc < 3, f"max |z| = {zc:.2f}")
    worse = float((grid.chooser_paper_rule - grid.chooser).max())
    add("Paper's choice rule never beats the optimal rule", worse < 1e-10, f"max (paper - optimal) = {worse:.1e}")
    lo_ok = (grid.chooser >= np.maximum(grid.call_T2, grid.put_T2) - 1e-9).all()
    hi_ok = (grid.chooser <= grid.call_T2 + grid.put_T2 + 1e-9).all()
    add("Bounds max(C,P) <= chooser <= C+P on all grid points", lo_ok and hi_ok, f"{len(grid)} points")
    ends = t1s.groupby("inputs").agg(first=("chooser", "first"), last=("chooser", "last"),
                                     lo=("lower_bound_max_CP", "first"), hi=("upper_bound_C_plus_P", "first"))
    e = float(max((ends["first"] - ends.lo).abs().max(), (ends["last"] - ends.hi).abs().max()))
    add("T1 = 0 gives max(C,P) and T1 = T2 gives C+P", e < 1e-9, f"max gap {e:.1e}")
    mono = all((g.sort_values("choice_date").chooser.diff().dropna() > 0).all() for _, g in t1s.groupby("inputs"))
    add("Chooser value rises with T1 (both input sets)", mono, f"{len(t1s)} points")
    par = float(np.max(np.abs(grid.call_T2 - grid.put_T2 - bsm.parity_gap(156.70, grid.strike, 1.0, grid.rate, grid.div_yield))))
    add("Put-call parity holds for the European legs", par < 1e-9, f"max gap {par:.1e}")
    add("Table 3: all 10 payoffs recompute from S_T2 and the choice", t3.payoff_ok.all(), f"{int(t3.payoff_ok.sum())}/10")
    agree = int((t3.choice == t3.paper_rule_choice).sum())
    add("Table 3: every choice follows 'call if S_T1 > K'", agree == 10, f"{agree}/10")
    add("Figure 2: first 10 points are Table 3's paths (within $0.30)", f2["first10_vs_table3_max_abs_diff"] < 0.30,
        f"max diff ${f2['first10_vs_table3_max_abs_diff']:.2f}")
    add("Figure 2: paper's 2,500 prices fit GBM with sigma = 28.2% (KS p > 0.05)", f2["ks_pvalue"] > 0.05,
        f"p = {f2['ks_pvalue']:.2f}, sd = {f2['logret_sd']:.4f}")
    add("Figure 2: paper's drift is r - q (|z| < 3)", abs(f2["z_drift_r_minus_q"]) < 3,
        f"z = {f2['z_drift_r_minus_q']:+.2f} (r only: z = {f2['z_drift_r_only']:+.2f})")
    dm = int(comp_summary.directions_match.sum())
    add("Figures 3-6: every call and put curve moves in the same direction as mine", dm == len(comp_summary),
        f"{dm}/{len(comp_summary)} figures")
    passed = sum(ch["passed"] for ch in checks)
    return {"passed": passed, "total": len(checks), "checks": checks}


# ---------------------------------------------------------------------------
# Report numbers
# ---------------------------------------------------------------------------
def _write_numbers(stats_: dict):
    """LaTeX macros so the report quotes exactly what the code computed."""
    b, sw, f2, ro, cs = stats_["bench"], stats_["swap"], stats_["fig2"], stats_["realised"], stats_["comp_summary"]
    me, grid, val = stats_["main_effects"], stats_["grid"], stats_["validation"]
    P, D = b["paper"], b["data"]

    def money(x):
        return f"$-$\\${-x:,.2f}" if x < -0.005 else f"\\${abs(x):,.2f}"

    def pct(x, nd=2):
        return f"{100 * x:.{nd}f}\\%"

    sw = sw.set_index("change")
    cs = cs.set_index("figure")
    me = me.set_index("input")
    macros = {
        "wVpaper": money(P["closed_form"]), "wVdata": money(D["closed_form"]),
        "wVdiff": money(D["closed_form"] - P["closed_form"]), "wVdiffabs": money(abs(D["closed_form"] - P["closed_form"])),
        "wVdiffpct": pct((D["closed_form"] - P["closed_form"]) / P["closed_form"], 1),
        "wVquad": f"{P['quadrature']:.6f}", "wVcf": f"{P['closed_form']:.6f}",
        "wMCpaper": money(P["mc"]["value"]), "wMCsepaper": f"{P['mc']['se']:.3f}",
        "wMCdata": money(D["mc"]["value"]), "wMCsedata": f"{D['mc']['se']:.3f}",
        "wMCzpaper": f"{(P['mc']['value'] - P['closed_form']) / P['mc']['se']:+.2f}",
        "wMCzdata": f"{(D['mc']['value'] - D['closed_form']) / D['mc']['se']:+.2f}",
        "wMCn": f"{P['mc']['n_paths']:,}",
        "wSEplain": f"{stats_['conv'].query('n_paths == 1000000 and not antithetic').se.iat[0]:.3f}",
        "wSEanti": f"{stats_['conv'].query('n_paths == 1000000 and antithetic').se.iat[0]:.3f}",
        "wVpaperrule": money(P["quadrature_paper_rule"]),
        "wRuleloss": f"{100 * (P['closed_form'] - P['quadrature_paper_rule']):.1f}",
        "wSwitch": money(P["switch_price"]),
        "wCallpaper": money(P["european_call_T2"]), "wPutpaper": money(P["european_put_T2"]),
        "wStraddlepaper": money(P["straddle_T2"]),
        "wCalldata": money(D["european_call_T2"]), "wPutdata": money(D["european_put_T2"]),
        "wSwapsigma": money(sw.loc["Volatility sigma", "diff"]), "wSwaprate": money(sw.loc["Risk-free rate r", "diff"]),
        "wSwapq": money(sw.loc["Dividend yield q", "diff"]), "wSwapspot": money(sw.loc["Spot price S0", "diff"]),
        "wSwapsigmaV": money(sw.loc["Volatility sigma", "value"]), "wSwaprateV": money(sw.loc["Risk-free rate r", "value"]),
        "wSwapqV": money(sw.loc["Dividend yield q", "value"]),
        "wVdataSeven": money(sw.loc["My data, same-day DGS1 (0.07%)", "value"]),
        "wGridN": f"{len(grid):,}", "wGridmin": money(grid.chooser.min()), "wGridmax": money(grid.chooser.max()),
        "wMEsigma": money(me.loc["sigma_source", "spread"]), "wMEstrike": money(me.loc["strike", "spread"]),
        "wMEtone": money(me.loc["choice_date", "spread"]), "wMErate": money(me.loc["rate_source", "spread"]),
        "wMEq": money(me.loc["div_yield_source", "spread"]),
        "wFtwoN": f"{f2['n_points']:,}", "wFtwomean": f"{f2['logret_mean']:.4f}", "wFtwose": f"{f2['logret_mean_se']:.4f}",
        "wFtwosd": pct(f2["logret_sd"], 1), "wFtwoks": f"{f2['ks_pvalue']:.2f}",
        "wFtwozrq": f"{f2['z_drift_r_minus_q']:+.1f}", "wFtwozr": f"{f2['z_drift_r_only']:+.1f}",
        "wFtwoexprq": f"{f2['expected_mean_drift_r_minus_q']:.4f}", "wFtwoexpr": f"{f2['expected_mean_drift_r_only']:.4f}",
        "wFtwocall": money(f2["paper_paths_call"]), "wFtwoput": money(f2["paper_paths_put"]),
        "wFtwocallse": f"{f2['paper_paths_call_se']:.2f}", "wFtwoputse": f"{f2['paper_paths_put_se']:.2f}",
        "wFtwotable": money(f2["first10_vs_table3_max_abs_diff"]),
        "wROone": money(ro["s_T1"]), "wROtwo": money(ro["s_T2"]), "wROpay": money(ro["payoff"]),
        "wROdayone": ro["choice_day"], "wROdaytwo": ro["expiry_day"],
        "wChecks": f"{val['passed']}/{val['total']}",
    }
    for f in ("fig3", "fig4", "fig5", "fig6"):
        tag = {"fig3": "Three", "fig4": "Four", "fig5": "Five", "fig6": "Six"}[f]
        macros[f"wMAEc{tag}"] = money(cs.loc[f, "mae_call"])
        macros[f"wMAEp{tag}"] = money(cs.loc[f, "mae_put"])
        macros[f"wPar{tag}"] = money(cs.loc[f, "paper_parity_gap_at_base"])
    macros["wParModel"] = money(cs.loc["fig3", "model_parity_gap_at_base"])
    macros["wParModelFive"] = money(cs.loc["fig5", "model_parity_gap_at_base"])
    lines = ["% Auto-generated by python -m src.week3_run. Do not edit by hand."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
    (DOC / "week3_numbers.tex").write_text("\n".join(lines) + "\n")


def run(write: bool = True) -> dict:
    cfg = load_config()
    bench = benchmarks(cfg)
    conv = convergence(cfg)
    grid = factorial_grid(cfg)
    me = main_effects(grid)
    sw = swap_table(cfg)
    t1s = choice_date_sweep(cfg)
    oat = one_at_a_time(cfg)
    comp, comp_summary = paper_figure_comparison(cfg, oat)
    t3 = table3_checks(cfg)
    f2 = fig2_checks(cfg)
    ro = realised_outcome(cfg)
    roll = rolling_values(cfg)
    val = validate(cfg, bench, conv, grid, sw, t1s, comp_summary, t3, f2)
    for ch in val["checks"]:
        print(f"  [{'PASS' if ch['passed'] else 'FAIL'}] {ch['check']}: {ch['detail']}")
    print(f"Week 3 validation: {val['passed']}/{val['total']} checks passed")
    if write:
        OUT.mkdir(parents=True, exist_ok=True)
        DOC.mkdir(parents=True, exist_ok=True)
        conv.to_csv(OUT / "mc_convergence.csv", index=False)
        grid.to_csv(OUT / "parameter_grid.csv", index=False)
        me.to_csv(OUT / "parameter_main_effects.csv", index=False)
        sw.to_csv(OUT / "swap_paper_to_data.csv", index=False)
        t1s.to_csv(OUT / "choice_date_sweep.csv", index=False)
        oat.to_csv(OUT / "one_at_a_time_sweeps.csv", index=False)
        comp.to_csv(OUT / "paper_figure_comparison.csv", index=False)
        comp_summary.to_csv(OUT / "paper_figure_summary.csv", index=False)
        t3.to_csv(OUT / "paper_table3_check.csv", index=False)
        roll.to_csv(OUT / "rolling_chooser_daily.csv", index_label="date")
        summary = {"benchmarks": bench, "paper_fig2": f2, "realised_outcome": ro, "validation": val}
        (OUT / "week3_results.json").write_text(json.dumps(summary, indent=2, default=float))
        _write_numbers({"conv": conv, "bench": bench, "swap": sw, "fig2": f2, "realised": ro, "comp_summary": comp_summary,
                        "main_effects": me, "grid": grid, "validation": val})
    return {"bench": bench, "conv": conv, "grid": grid, "main_effects": me, "swap": sw, "t1_sweep": t1s,
            "one_at_a_time": oat, "comparison": comp, "comparison_summary": comp_summary, "table3": t3,
            "fig2": f2, "realised": ro, "rolling": roll, "validation": val}


def main():
    ap = argparse.ArgumentParser(description="Week 3 BSM chooser replication")
    ap.add_argument("--check", action="store_true", help="validate only, write nothing")
    args = ap.parse_args()
    res = run(write=not args.check)
    if res["validation"]["passed"] != res["validation"]["total"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
