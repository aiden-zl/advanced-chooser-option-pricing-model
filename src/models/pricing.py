"""Optimized, vectorized option pricing for Week 4.

Week 4 prices tens of thousands of listed options and about 500 daily choosers, so
everything here works on whole NumPy arrays at once (no Python loops over options).
The Week 3 module ``bsm.py`` stays the readable reference; tests check that the two agree.

Contents
--------
* ``bs_price`` / ``bs_vega``     European BSM price and vega (scipy.special.ndtr, which is
                                  several times faster than scipy.stats.norm.cdf).
* ``implied_vol_european``       Newton's method with a bisection safeguard, vectorized.
* ``american_crr``               Cox-Ross-Rubinstein binomial tree with early exercise,
                                  vectorized across options (loops only over time steps).
* ``implied_vol_american``       De-Americanization: inverts a listed (American) price to the
                                  volatility of the equivalent European option.
* ``chooser_from_legs``          Rubinstein chooser with a separate volatility (and rate)
                                  for each leg, so it can use the market's implied volatility
                                  surface. With one volatility it equals ``bsm.chooser_closed_form``.

Conventions: rates and yields are continuously compounded decimals, times are in years,
``is_call`` is a boolean array (True = call, False = put).
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr

SQRT_2PI = np.sqrt(2.0 * np.pi)
IV_MIN, IV_MAX = 0.01, 3.0   # search range for implied volatility (1% to 300%)


def _arrays(*xs):
    return [a.astype(float) for a in np.broadcast_arrays(*map(np.asarray, xs))]


# ---------------------------------------------------------------------------
# European BSM
# ---------------------------------------------------------------------------
def bs_price(S, K, T, r, q, sigma, is_call):
    """European call or put price with continuous dividend yield q (vectorized)."""
    S, K, T, r, q, sigma = _arrays(S, K, T, r, q, sigma)
    is_call = np.broadcast_to(np.asarray(is_call, bool), S.shape)
    sd = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / sd
    d2 = d1 - sd
    df_q, df_r = np.exp(-q * T), np.exp(-r * T)
    call = S * df_q * ndtr(d1) - K * df_r * ndtr(d2)
    put = K * df_r * ndtr(-d2) - S * df_q * ndtr(-d1)
    return np.where(is_call, call, put)


def bs_vega(S, K, T, r, q, sigma):
    """dPrice/dsigma, the same for calls and puts."""
    S, K, T, r, q, sigma = _arrays(S, K, T, r, q, sigma)
    sd = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / sd
    return S * np.exp(-q * T) * np.exp(-0.5 * d1**2) / SQRT_2PI * np.sqrt(T)


def no_arbitrage_bounds(S, K, T, r, q, is_call):
    """European price bounds: (intrinsic value of the forward, upper limit)."""
    S, K, T, r, q = _arrays(S, K, T, r, q)
    fwd_s, fwd_k = S * np.exp(-q * T), K * np.exp(-r * T)
    lower = np.where(is_call, np.maximum(fwd_s - fwd_k, 0), np.maximum(fwd_k - fwd_s, 0))
    upper = np.where(is_call, fwd_s, fwd_k)
    return lower, upper


def implied_vol_european(price, S, K, T, r, q, is_call, tol=1e-9, max_iter=100):
    """Volatility that makes the European BSM price equal ``price``.

    Newton steps (fast near the answer) inside a bracket [lo, hi] that shrinks every
    iteration, so a bad Newton step falls back to bisection and the search cannot
    diverge. Prices outside the no-arbitrage bounds return NaN.
    """
    price, S, K, T, r, q = _arrays(price, S, K, T, r, q)
    is_call = np.broadcast_to(np.asarray(is_call, bool), S.shape)
    lower, upper = no_arbitrage_bounds(S, K, T, r, q, is_call)
    ok = (price > lower + 1e-10) & (price < upper) & (T > 0)
    lo, hi = np.full(S.shape, IV_MIN), np.full(S.shape, IV_MAX)
    sig = np.full(S.shape, 0.3)
    for _ in range(max_iter):
        diff = bs_price(S, K, T, r, q, sig, is_call) - price
        lo = np.where(diff < 0, sig, lo)
        hi = np.where(diff > 0, sig, hi)
        if np.all(np.abs(diff[ok]) < tol):
            break
        step = sig - diff / np.maximum(bs_vega(S, K, T, r, q, sig), 1e-12)
        sig = np.where((step > lo) & (step < hi), step, 0.5 * (lo + hi))
    return np.where(ok, sig, np.nan)


# ---------------------------------------------------------------------------
# American options (listed JPM options can be exercised early)
# ---------------------------------------------------------------------------
def american_crr(S, K, T, r, q, sigma, is_call, steps=200, european=False):
    """American option price on a Cox-Ross-Rubinstein binomial tree (vectorized).

    All options are rolled back together: the arrays have one row per option and one
    column per tree node, and only the loop over time steps is in Python.
    With european=True it also returns the same tree's European price (no early
    exercise). Their difference is the early-exercise premium with the tree's own
    discretization error cancelled out.
    """
    arrs = _arrays(S, K, T, r, q, sigma, is_call)
    shape = arrs[0].shape
    S, K, T, r, q, sigma = (a.ravel() for a in arrs[:6])
    is_call = arrs[6].ravel().astype(bool)
    dt = T / steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1 / u
    p = (np.exp((r - q) * dt) - d) / (u - d)
    disc = np.exp(-r * dt)
    sign = np.where(is_call, 1.0, -1.0)[:, None]
    j = np.arange(steps + 1)
    st = S[:, None] * u[:, None] ** (2 * j - steps)            # stock at expiry, node j
    v = np.maximum(sign * (st - K[:, None]), 0)
    ve = v.copy()
    pu, pd_, dc = p[:, None], 1 - p[:, None], disc[:, None]
    for n in range(steps - 1, -1, -1):
        st = st[:, 1:n + 2] / u[:, None]                        # stock one step earlier
        v = np.maximum(dc * (pu * v[:, 1:n + 2] + pd_ * v[:, :n + 1]), sign * (st - K[:, None]))
        if european:
            ve = dc * (pu * ve[:, 1:n + 2] + pd_ * ve[:, :n + 1])
    out = v[:, 0].reshape(shape), ve[:, 0].reshape(shape)
    return out if european else out[0]


def implied_vol_american(price, S, K, T, r, q, is_call, steps=150, iterations=3):
    """Implied volatility of a listed American option, reported as a European volatility.

    De-Americanization (the approach OptionMetrics uses): the early-exercise premium is
    estimated with the binomial tree and removed, then the European formula is inverted.
    Repeating a few times converges because the premium changes slowly with volatility.
    Returns (implied vol, early-exercise premium).
    """
    price, S, K, T, r, q = _arrays(price, S, K, T, r, q)
    is_call = np.broadcast_to(np.asarray(is_call, bool), S.shape)
    sig = implied_vol_european(price, S, K, T, r, q, is_call)
    eep = np.zeros_like(price)
    for _ in range(iterations):
        good = np.isfinite(sig)
        eep_new = np.zeros_like(price)
        if good.any():
            amer, euro = american_crr(S[good], K[good], T[good], r[good], q[good], sig[good], is_call[good],
                                      steps, european=True)
            eep_new[good] = np.maximum(amer - euro, 0)
        eep = eep_new
        sig = implied_vol_european(price - eep, S, K, T, r, q, is_call)
    return sig, eep


# ---------------------------------------------------------------------------
# Chooser with leg-specific inputs
# ---------------------------------------------------------------------------
def chooser_from_legs(S, K, T1, T2, q, r1, r2, sigma_call, sigma_put):
    """Rubinstein chooser V0 = C(K, T2) + e^{-q tau} P(K*, T1), tau = T2 - T1.

    r1, r2  zero rates to T1 and T2. The rate between T1 and T2 is the forward rate
            f = (r2 T2 - r1 T1) / tau, so the switch strike is K* = K e^{-(f - q) tau}.
    sigma_call  volatility for the call leg (strike K, expiry T2)
    sigma_put   volatility for the put leg (strike K*, expiry T1)

    The decomposition is put-call parity at T1, which holds for any model, so if both
    legs are priced at market volatilities the result is a market (synthetic) chooser
    price. Returns (value, call leg, scaled put leg, K*).
    """
    S, K, T1, T2, q, r1, r2, sc, sp = _arrays(S, K, T1, T2, q, r1, r2, sigma_call, sigma_put)
    tau = T2 - T1
    fwd = (r2 * T2 - r1 * T1) / tau
    k_star = K * np.exp(-(fwd - q) * tau)
    call = bs_price(S, K, T2, r2, q, sc, True)
    put = np.exp(-q * tau) * bs_price(S, k_star, T1, r1, q, sp, False)
    return call + put, call, put, k_star
