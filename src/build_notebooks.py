"""Build, execute and export the two Week 3 notebooks.

The notebooks are generated from this script so their text and code stay in sync with
the model module. Running it writes executed notebooks to notebooks/ and HTML copies
(which open on a phone) to deliverables/week3/notebooks_html/.

Usage:  python -m src.build_notebooks
"""

from __future__ import annotations

import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter

from .data_sources.config import ROOT

NB_DIR = ROOT / "notebooks"
HTML_DIR = ROOT / "deliverables" / "week3" / "notebooks_html"

HEADER = """**Aiden Leong** · Goldman Sachs Online Internship, Quantitative Research & Trading · Supervisor: Tyler Chan
Repository: https://github.com/aiden-zl/advanced-chooser-option-pricing-model"""

SETUP = """import sys, pathlib
ROOT = pathlib.Path.cwd().resolve()
ROOT = ROOT.parent if ROOT.name == "notebooks" else ROOT
sys.path.insert(0, str(ROOT))

import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import Code, display
from src.models import bsm
from src.models.params import load_config, paper_inputs, data_inputs, grid_candidates
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE = "#2a78d6", "#eb6834"

def show(func):
    \"\"\"Display the source code of a model function.\"\"\"
    import inspect
    display(Code(inspect.getsource(func), language="python"))"""


def md(s):
    return nbformat.v4.new_markdown_cell(s.strip())


def code(s):
    return nbformat.v4.new_code_cell(s.strip())


def model_notebook():
    cells = [
        md(f"""
# Week 3: BSM chooser option model
{HEADER}

This notebook is the working model for the chooser option in Huang, Wang & Wan (2021). The code lives in
`src/models/bsm.py`, so the tests, the validation notebook and later weeks all use exactly the same functions.
Each section below prints the function's source code and then runs it.

**Contract (from `config/bsm_params.toml`):** strike K = \\$150, choice date T1 = 0.5 years, expiry T2 = 1 year.
"""),
        code(SETUP),
        code("""cfg = load_config()
P, D = paper_inputs(cfg), data_inputs(cfg)
pd.DataFrame({"Paper (Table 2)": P.as_kwargs(), "My data (Week 2 features, 2021-08-23)": D.as_kwargs()})"""),
        md(r"""
## 1. European call and put (Black-Scholes-Merton)

With a continuous dividend yield $q$:

$$C = S e^{-qT} N(d_1) - K e^{-rT} N(d_2), \qquad P = K e^{-rT} N(-d_2) - S e^{-qT} N(-d_1),$$
$$d_1 = \frac{\ln(S/K) + (r - q + \sigma^2/2)T}{\sigma\sqrt{T}}, \qquad d_2 = d_1 - \sigma\sqrt{T}.$$
"""),
        code("show(bsm.bs_call_put)"),
        code("""# Check against the standard textbook example (Hull): S=42, K=40, r=10%, sigma=20%, T=0.5 -> 4.76 and 0.81
c, p = bsm.bs_call_put(42, 40, 0.5, 0.10, 0.0, 0.20)
print(f"call = {c:.2f}, put = {p:.2f}")
# Put-call parity: C - P = S e^(-qT) - K e^(-rT)
c, p = bsm.bs_call_put(P.spot, P.strike, P.expiry, P.rate, P.div_yield, P.sigma)
print(f"Paper inputs, 1-year: call = {c:.4f}, put = {p:.4f}, C - P = {c - p:.6f}, parity = {bsm.parity_gap(P.spot, P.strike, P.expiry, P.rate, P.div_yield):.6f}")"""),
        md(r"""
## 2. Chooser option: closed form (Rubinstein, 1991)

At $T_1$ the holder takes whichever is worth more, $\max\{C(S_{T_1}), P(S_{T_1})\}$ with $\tau = T_2 - T_1$ left.
Put-call parity turns this into a call to $T_2$ plus a put to $T_1$:

$$V_0 = C(S_0, K, T_2) + e^{-q\tau} P\big(S_0,\; K e^{-(r-q)\tau},\; T_1\big).$$
"""),
        code("show(bsm.chooser_closed_form)"),
        code("""v = bsm.chooser_closed_form(**P.as_kwargs())
call_leg, _ = bsm.bs_call_put(P.spot, P.strike, P.expiry, P.rate, P.div_yield, P.sigma)
print(f"Chooser value, paper inputs: ${v:.4f}  (= call to T2 ${call_leg:.4f} + put leg ${v - call_leg:.4f})")
print(f"Switch price at T1 (call if S_T1 is above it): ${bsm.switch_price(P.strike, P.choice_date, P.expiry, P.rate, P.div_yield):.2f}")"""),
        md("""
## 3. The paper's method: two-step simulation

The paper simulates the stock to the choice date, picks call or put, simulates again to expiry and records the payoff.
I follow the same steps under the risk-neutral measure, with drift $r - q$, and discount the average payoff.
"""),
        code("show(bsm.simulate_two_step)"),
        code("show(bsm.chooser_monte_carlo)"),
        code("""sim = bsm.simulate_two_step(**P.as_kwargs(), n_paths=10, seed=7, antithetic=False)
pd.DataFrame({"S at T1": sim["s1"], "choice": np.where(sim["call_chosen"], "CALL", "PUT"),
              "S at T2": sim["s2"], "payoff at T2": sim["payoff"]}).round(2)"""),
        code("""mc = bsm.chooser_monte_carlo(**P.as_kwargs(), n_paths=cfg["simulation"]["n_paths"], seed=cfg["simulation"]["seed"])
print(f"Simulation, {mc['n_paths']:,} paths: ${mc['value']:.3f} (standard error {mc['se']:.3f}); "
      f"95% interval ${mc['ci95'][0]:.2f} to ${mc['ci95'][1]:.2f}; call chosen on {mc['call_share']:.1%} of paths")"""),
        md("""
## 4. A third check: numerical integration

The chooser value is the discounted expected value at $T_1$ of $\\max(C, P)$. Integrating that over the normal
shock to $\\ln S_{T_1}$ gives a value with no simulation noise, computed independently of the closed form.
"""),
        code("show(bsm.chooser_quadrature)"),
        code("""rows = {}
for name, inp in (("Paper inputs", P), ("My data inputs", D)):
    r = bsm.price_all(inp, n_paths=cfg["simulation"]["n_paths"], seed=cfg["simulation"]["seed"])
    rows[name] = {"Closed form": r["closed_form"], "Integration": r["quadrature"], "Simulation": r["mc"]["value"],
                  "Simulation s.e.": r["mc"]["se"], "Paper's rule (S_T1 > K)": r["quadrature_paper_rule"],
                  "European call (T2)": r["european_call_T2"], "European put (T2)": r["european_put_T2"]}
pd.DataFrame(rows)"""),
        md("""
## 5. The paper's choice rule

The paper picks the call when $S_{T_1} > K$. The value-maximising rule picks the call when $S_{T_1} > K e^{-(r-q)\\tau}$
(\\$151.64 with the paper's inputs). Between \\$150 and \\$151.64 the paper's rule takes the call when the put is worth a
little more, so its value is slightly lower, by under 2 cents here.
"""),
        md("""
## 6. Parameter combinations

I priced every combination of the candidate inputs listed in the config file: 5 volatilities, 6 rates,
2 dividend yields, 3 choice dates and 3 strikes (540 combinations). All candidates are values on 23 Aug 2021.
"""),
        code("""cand = grid_candidates(cfg)
pd.DataFrame([(k, s, v) for k, d in cand.items() for s, v in d.items()], columns=["input", "source", "value"])"""),
        code("""import itertools
rows = []
for (ss, sv), (rs, rv), (qs, qv), T1, K in itertools.product(cand["sigma"].items(), cand["rate"].items(),
        cand["div_yield"].items(), cfg["grid"]["choice_dates"], cfg["grid"]["strikes"]):
    rows.append(dict(sigma_source=ss, rate_source=rs, div_yield_source=qs, choice_date=T1, strike=K,
                     chooser=bsm.chooser_closed_form(D.spot, K, T1, 1.0, rv, qv, sv)))
grid = pd.DataFrame(rows)
print(f"{len(grid)} combinations, values from ${grid.chooser.min():.2f} to ${grid.chooser.max():.2f}")
# How much does each input move the average value?
pd.DataFrame({c: grid.groupby(c).chooser.mean().agg(["min", "max"]) for c in
              ["sigma_source", "choice_date", "strike", "rate_source", "div_yield_source"]}).T.assign(
    spread=lambda t: t["max"] - t["min"]).sort_values("spread", ascending=False)"""),
        code("""# Volatility source x rate source at K = $150, T1 = 0.5, q = my data
grid[(grid.strike == 150) & (grid.choice_date == 0.5) & (grid.div_yield_source == "div_yield")].pivot(
    index="sigma_source", columns="rate_source", values="chooser").round(2)"""),
        code("""# One input at a time, the rest at the paper's values (the paper's Figures 3-6, here for the chooser too)
fig, axes = plt.subplots(1, 4, figsize=(13, 3))
for ax, (field, xs, lab) in zip(axes, [("sigma", np.linspace(0.1, 0.9, 81), "sigma"), ("strike", np.linspace(50, 450, 81), "K"),
                                       ("rate", np.linspace(0.001, 0.08, 80), "r"), ("div_yield", np.linspace(0.001, 0.08, 80), "q")]):
    vals = [P.replace(**{field: float(x)}) for x in xs]
    ch = [bsm.chooser_closed_form(**v.as_kwargs()) for v in vals]
    cp = np.array([bsm.bs_call_put(v.spot, v.strike, v.expiry, v.rate, v.div_yield, v.sigma) for v in vals])
    ax.plot(xs, ch, color="black", lw=2, label="chooser"); ax.plot(xs, cp[:, 0], color=ORANGE, label="call")
    ax.plot(xs, cp[:, 1], color=BLUE, label="put"); ax.set_xlabel(lab)
axes[0].set_ylabel("value, $"); axes[0].legend(frameon=False); plt.tight_layout(); plt.show()"""),
        code("""# Choice date from 0 (a plain call) to T2 (a straddle)
T1s = np.linspace(0, 1, 101)
for inp, col, lab in ((P, ORANGE, "paper inputs"), (D, BLUE, "my data inputs")):
    plt.plot(T1s, [bsm.chooser_closed_form(**inp.replace(choice_date=float(t)).as_kwargs()) for t in T1s], color=col, label=lab)
plt.xlabel("choice date T1, years"); plt.ylabel("chooser value, $"); plt.legend(frameon=False); plt.show()"""),
        md("""
## Summary

* Three independent methods give the same chooser price: \\$29.13 with the paper's inputs and \\$28.14 with my data.
* Volatility is the input that matters: across the grid it moves the average value by about \\$12, while the six
  rate choices move it by about 1 cent.
* A later choice date is worth more, rising from the call alone (T1 = 0) to the straddle (T1 = T2).

The comparison against the paper's own tables and figures is in `week3_validation.ipynb`.
"""),
    ]
    return cells


def validation_notebook():
    cells = [
        md(f"""
# Week 3: Validation against the paper
{HEADER}

The paper (Huang, Wang & Wan, 2021) does not report a chooser price. It reports ten simulated paths (Table 3), a chart
of 2,500 simulated expiry prices (Figure 2) and four sensitivity charts (Figures 3-6). The charts are vector graphics,
so I read every point's exact position from the PDF (`src/paper_reference.py`); the values are in `data/reference/`.
This notebook compares my model with each of them, then compares the paper's inputs with my data-derived inputs.
"""),
        code(SETUP),
        code("""from src.week3_run import run
res = run(write=False)
pd.DataFrame(res["validation"]["checks"])[["check", "passed", "detail"]]"""),
        md("## 1. The three pricing methods agree"),
        code("""conv = res["conv"]
exact = res["bench"]["paper"]["closed_form"]
for anti, col in ((False, ORANGE), (True, BLUE)):
    g = conv[conv.antithetic == anti]
    plt.errorbar(g.n_paths * (1.03 if anti else 0.97), g.value, yerr=1.96 * g.se, fmt="o", color=col, capsize=3,
                 label="antithetic" if anti else "plain")
plt.axhline(exact, color="black", ls="--", label=f"closed form ${exact:.2f}")
plt.xscale("log"); plt.xlabel("paths"); plt.ylabel("chooser value, $"); plt.legend(frameon=False); plt.show()
conv.round(4)"""),
        md("""
## 2. The paper's Table 3

Every payoff recomputes from the expiry price and the choice, and every choice follows "call if the T1 price is
above \\$150". The implied normal shocks z1 and z2 are what my GBM step needs to produce each price.
"""),
        code("""res["table3"][["s_T1", "choice", "s_T2", "payoff", "payoff_recomputed", "optimal_rule_choice", "z1", "z2"]].round(3)"""),
        md("""
## 3. The paper's Figure 2: its 2,500 simulated expiry prices

The first ten points in Figure 2 are Table 3's ten paths, so the table and the chart come from one simulation.
If the paper simulated the BSM model with its own inputs, the log returns should be normal with standard deviation
28.2% and mean $(r - q - \\sigma^2/2)T$.
"""),
        code("""f2 = res["fig2"]
pd.Series({k: v for k, v in f2.items()}).to_frame("value")"""),
        code("""fig2 = pd.read_csv(ROOT / "data/reference/paper_fig2_simulated.csv")
from scipy.stats import norm
x = np.linspace(40, 420, 400)
P = paper_inputs(load_config())
m =np.log(P.spot) + (P.rate - P.div_yield - P.sigma**2 / 2)
plt.hist(fig2.s_T2, bins=60, density=True, color=BLUE, alpha=0.5, label="paper's 2,500 prices")
plt.plot(x, norm.pdf(np.log(x), m, P.sigma) / x, color=ORANGE, lw=2, label="BSM lognormal, Table 2 inputs")
plt.xlabel("price at T2, $"); plt.legend(frameon=False); plt.show()"""),
        md("""
## 4. The paper's Figures 3-6

These charts show 1-year European call and put values as one input changes. My lines use the paper's Table 2 inputs.
Every curve moves in the same direction as mine, but the levels differ by \\$1-2 on average. The parity gap
C - P does not depend on volatility, so it tests the paper's rate and dividend settings directly: at the Table 2
inputs it should be \\$3.32, but Figures 3, 4 and 6 show about \\$5.9, and Figure 5 shows \\$2.92 at r = 0.1\\% (where it should be \\$3.24). The four charts
therefore used different, unstated settings, so the exact convention cannot be recovered from the paper.
"""),
        code("""res["comparison_summary"].round(3)"""),
        code("""comp = res["comparison"]
fig, axes = plt.subplots(1, 4, figsize=(13, 3))
for ax, f in zip(axes, ["fig3", "fig4", "fig5", "fig6"]):
    g = comp[comp.figure == f]
    for s, col in (("call", ORANGE), ("put", BLUE)):
        h = g[g.series == s]
        ax.plot(h.x, h.model, color=col); ax.scatter(h.x, h.value, s=6, color=col, alpha=0.5)
    ax.set_title(f); ax.set_xlabel(g.variable.iat[0])
plt.tight_layout(); plt.show()"""),
        md("## 5. Paper inputs against my data inputs"),
        code("""res["swap"].round(4)"""),
        md("""
Replacing the paper's 28.2% volatility with my 27.2% lowers the price by about \\$1.00. The rate and dividend
changes move it by under 1 cent each, and the spot price is identical, so the volatility gap from Week 1 explains
almost all of the difference.

## 6. What actually happened to this contract
"""),
        code("""pd.Series(res["realised"]).to_frame("value")"""),
        md("""
JPM closed below the switch price on the choice date, so the holder would have chosen the put. JPM then fell to
\\$115.52, and the put paid \\$34.48 at expiry, against a premium of \\$29.13 a year earlier. This is a single outcome,
not a test of the model; Week 4 compares model prices with market prices.
"""),
    ]
    return cells


def build(name, cells):
    nb = nbformat.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(NB_DIR)}}).execute()
    path = NB_DIR / f"{name}.ipynb"
    nbformat.write(nb, path)
    html, _ = HTMLExporter(template_name="lab").from_notebook_node(nb)
    (HTML_DIR / f"{name}.html").write_text(html)
    print("wrote", path.relative_to(ROOT), "and", (HTML_DIR / f"{name}.html").relative_to(ROOT))


def main():
    NB_DIR.mkdir(exist_ok=True)
    HTML_DIR.mkdir(parents=True, exist_ok=True)
    build("week3_bsm_model", model_notebook())
    build("week3_validation", validation_notebook())


if __name__ == "__main__":
    main()
