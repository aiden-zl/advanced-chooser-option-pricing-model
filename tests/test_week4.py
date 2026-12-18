"""Week 4 tests: optimized pricing code and the synthetic chooser benchmark (offline)."""

import numpy as np
import pandas as pd
import pytest

from src.models import bsm, pricing
from src.week4_run import OUT, surface_value


def test_vectorized_prices_match_week3_reference():
    rng = np.random.default_rng(0)
    S, K = rng.uniform(100, 300, 200), rng.uniform(100, 300, 200)
    T, s = rng.uniform(0.05, 2, 200), rng.uniform(0.1, 0.8, 200)
    c, p = bsm.bs_call_put(S, K, T, 0.03, 0.02, s)
    assert np.allclose(pricing.bs_price(S, K, T, 0.03, 0.02, s, True), c, atol=1e-10)
    assert np.allclose(pricing.bs_price(S, K, T, 0.03, 0.02, s, False), p, atol=1e-10)
    v1 = bsm.chooser_closed_form(S, K, 0.5, 1.0, 0.03, 0.02, s)
    v2 = pricing.chooser_from_legs(S, K, 0.5, 1.0, 0.02, 0.03, 0.03, s, s)[0]
    assert np.allclose(v1, v2, atol=1e-10)


def test_leg_chooser_with_rate_term_structure_matches_quadrature():
    """With r1 != r2 the forward rate sets K*; check against direct integration at T1."""
    S, K, q, r1, r2, sig = 250.0, 240.0, 0.02, 0.045, 0.040, 0.27
    v = float(pricing.chooser_from_legs(S, K, 0.5, 1.0, q, r1, r2, sig, sig)[0])
    f = (r2 * 1.0 - r1 * 0.5) / 0.5
    z = np.linspace(-10, 10, 400_001)  # fine grid: the max() has a kink, so avoid Gauss rules here
    s1 = S * np.exp((r1 - q - 0.5 * sig**2) * 0.5 + sig * np.sqrt(0.5) * z)
    c, p = bsm.bs_call_put(s1, K, 0.5, f, q, sig)
    direct = np.exp(-r1 * 0.5) * np.trapezoid(np.maximum(c, p) * np.exp(-0.5 * z**2), z) / np.sqrt(2 * np.pi)
    assert v == pytest.approx(direct, abs=1e-6)


def test_implied_vol_round_trip():
    rng = np.random.default_rng(1)
    s = rng.uniform(0.08, 1.2, 1000)
    K, T = rng.uniform(150, 350, 1000), rng.uniform(0.05, 2, 1000)
    ic = rng.random(1000) < 0.5
    p = pricing.bs_price(250, K, T, 0.04, 0.02, s, ic)
    iv = pricing.implied_vol_european(p, 250, K, T, 0.04, 0.02, ic)
    ok = np.isfinite(iv)
    assert ok.mean() > 0.97  # the rest are prices too close to their lower bound to invert
    # the solver matches the price; the volatility itself is only pinned down where vega is not tiny
    back = pricing.bs_price(250, K, T, 0.04, 0.02, iv, ic)
    assert np.max(np.abs(back[ok] - p[ok])) < 1e-6
    vega_ok = ok & (pricing.bs_vega(250, K, T, 0.04, 0.02, s) > 1.0)
    assert np.max(np.abs(iv[vega_ok] - s[vega_ok])) < 1e-6


def test_american_tree():
    # Hull, Options Futures and Other Derivatives: American put S=K=50, r=10%, T=5 months, sigma=40%
    assert float(pricing.american_crr(50, 50, 5 / 12, 0.10, 0.0, 0.40, False, 1000)) == pytest.approx(4.28, abs=0.01)
    # Without dividends an American call is never exercised early, so it equals the European call
    am = float(pricing.american_crr(100, 100, 1.0, 0.05, 0.0, 0.25, True, 1000))
    assert am == pytest.approx(float(pricing.bs_price(100, 100, 1.0, 0.05, 0.0, 0.25, True)), abs=0.01)


def test_american_implied_vol_out_of_the_money():
    rng = np.random.default_rng(2)
    n = 300
    S, s = 250.0, rng.uniform(0.15, 0.6, n)
    K = S * rng.uniform(0.85, 0.99, n)  # out-of-the-money puts, as used in the benchmark
    T = rng.uniform(0.1, 1.2, n)
    price = pricing.american_crr(S, K, T, 0.045, 0.02, s, False, 600)
    iv, eep = pricing.implied_vol_american(price, S, K, T, 0.045, 0.02, False)
    assert np.max(np.abs(iv - s)) < 2e-3
    assert np.all(eep >= 0)


def test_surface_interpolates_total_variance():
    day = pd.DataFrame({
        "expiry": pd.to_datetime(["2026-01-16"] * 2 + ["2026-07-17"] * 2),
        "tenor": [0.4, 0.4, 0.9, 0.9], "strike": [190.0, 210.0, 190.0, 210.0],
        "is_call": [False, True, False, True], "iv": [0.30, 0.30, 0.20, 0.20]})
    v = surface_value(day, 200.0, 0.5, 200.0, 5.0)
    w = 0.3**2 * 0.4 + (0.2**2 * 0.9 - 0.3**2 * 0.4) * (0.5 - 0.4) / (0.9 - 0.4)
    assert v == pytest.approx(np.sqrt(w / 0.5))
    assert np.isnan(surface_value(day, 200.0, 1.5, 200.0, 5.0))   # no expiry beyond 1.5 years
    assert np.isnan(surface_value(day, 260.0, 0.5, 200.0, 5.0))   # strike far outside the smile


@pytest.mark.skipif(not (OUT / "option_iv.csv").exists(), reason="Week 4 option table not built")
def test_week4_run_checks_pass():
    from src.week4_run import run
    res = run(write=False)
    failed = [c["check"] for c in res["checks"] if not c["passed"]]
    assert not failed, failed
