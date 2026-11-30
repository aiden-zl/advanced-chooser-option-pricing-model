"""Week 3 tests: the BSM chooser model (offline, seeded, tolerance-based)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models import bsm
from src.models.params import data_inputs, grid_candidates, load_config, paper_inputs

P = dict(spot=156.70, strike=150.0, choice_date=0.5, expiry=1.0, rate=0.0015, div_yield=0.0233, sigma=0.282)


def test_european_textbook_value():
    # Hull's standard textbook example: S=42, K=40, r=10%, sigma=20%, T=0.5 -> c=4.76, p=0.81
    c, p = bsm.bs_call_put(42, 40, 0.5, 0.10, 0.0, 0.20)
    assert c == pytest.approx(4.76, abs=0.005)
    assert p == pytest.approx(0.81, abs=0.005)


def test_put_call_parity_random_inputs():
    rng = np.random.default_rng(1)
    S, K = rng.uniform(50, 300, 500), rng.uniform(50, 300, 500)
    T, r, q, s = rng.uniform(0.05, 3, 500), rng.uniform(0, 0.1, 500), rng.uniform(0, 0.08, 500), rng.uniform(0.05, 1, 500)
    c, p = bsm.bs_call_put(S, K, T, r, q, s)
    np.testing.assert_allclose(c - p, bsm.parity_gap(S, K, T, r, q), atol=1e-9)


def test_paper_inputs_week1_value():
    assert bsm.chooser_closed_form(**P) == pytest.approx(29.1299, abs=1e-4)


def test_closed_form_equals_quadrature():
    rng = np.random.default_rng(2)
    for _ in range(50):
        kw = dict(spot=rng.uniform(80, 250), strike=rng.uniform(80, 250), choice_date=rng.uniform(0.05, 0.95),
                  expiry=1.0, rate=rng.uniform(0, 0.08), div_yield=rng.uniform(0, 0.06), sigma=rng.uniform(0.1, 0.8))
        assert bsm.chooser_quadrature(**kw) == pytest.approx(float(bsm.chooser_closed_form(**kw)), abs=1e-8)


def test_limits_in_choice_date():
    c, p = bsm.bs_call_put(P["spot"], P["strike"], P["expiry"], P["rate"], P["div_yield"], P["sigma"])
    assert bsm.chooser_closed_form(**{**P, "choice_date": 0.0}) == pytest.approx(max(c, p), abs=1e-12)
    assert bsm.chooser_closed_form(**{**P, "choice_date": 1.0}) == pytest.approx(c + p, abs=1e-12)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_monte_carlo_unbiased(seed):
    exact = float(bsm.chooser_closed_form(**P))
    r = bsm.chooser_monte_carlo(**P, n_paths=200_000, seed=seed)
    assert abs(r["value"] - exact) < 4 * r["se"]


def test_paper_rule_is_never_better():
    for K in (120, 140, 150, 160, 190):
        kw = {**P, "strike": K}
        assert bsm.chooser_quadrature(**kw, rule="paper") <= bsm.chooser_quadrature(**kw) + 1e-12


def test_config_and_data_inputs():
    cfg = load_config()
    assert (cfg["contract"]["strike"], cfg["contract"]["choice_date"], cfg["contract"]["expiry"]) == (150.0, 0.5, 1.0)
    assert paper_inputs(cfg).as_kwargs() == P
    d = data_inputs(cfg)
    assert d.spot == 156.70
    assert d.sigma == pytest.approx(0.2722, abs=5e-5)
    assert d.div_yield == pytest.approx(0.0230, abs=5e-5)
    assert d.rate == pytest.approx(0.0006, abs=1e-12)
    cand = grid_candidates(cfg)
    assert set(cand) == {"sigma", "rate", "div_yield"} and all(len(v) >= 2 for v in cand.values())


def test_paper_table3_consistent():
    t = pd.read_csv("data/reference/paper_table3.csv")
    pay = np.where(t.choice == "CALL", np.maximum(t.s_T2 - 150, 0), np.maximum(150 - t.s_T2, 0))
    np.testing.assert_allclose(pay, t.payoff, atol=0.006)


def test_week3_checks_all_pass():
    from src.week3_run import run
    v = run(write=False)["validation"]
    assert v["passed"] == v["total"], [c for c in v["checks"] if not c["passed"]]
