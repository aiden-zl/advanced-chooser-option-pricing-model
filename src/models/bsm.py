"""Black-Scholes-Merton pricing of a simple chooser option (Week 3).

A simple chooser lets the holder decide at the choice date T1 whether the option is a
European call or a European put. Both have strike K and expiry T2 > T1. The stock pays
a continuous dividend yield q and the risk-free rate r is constant.

This module has three independent ways to price the chooser, so each can check the
others:

1. ``chooser_closed_form``: Rubinstein's (1991) formula, a call to T2 plus a put to T1.
2. ``chooser_quadrature``: the expected value at T1 of max(call, put), computed by
   numerical integration (Gauss-Legendre) over the T1 stock price.
3. ``chooser_monte_carlo``: the paper's two-step simulation. Simulate S at T1, choose,
   simulate S at T2, and discount the payoff.

Methods 2 and 3 also accept the paper's choice rule ("call if S_T1 > K"), which is not
quite the value-maximising rule. All functions accept NumPy arrays (broadcasting).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import norm

RULES = ("optimal", "paper")


@dataclass(frozen=True)
class ChooserInputs:
    """Inputs for one chooser valuation. Decimals, years."""

    spot: float        # S0
    strike: float      # K
    choice_date: float # T1
    expiry: float      # T2
    rate: float        # r, continuously compounded
    div_yield: float   # q, continuous
    sigma: float       # volatility

    def as_kwargs(self) -> dict:
        return asdict(self)

    def replace(self, **changes) -> "ChooserInputs":
        return ChooserInputs(**{**asdict(self), **changes})


# ---------------------------------------------------------------------------
# European options
# ---------------------------------------------------------------------------
def bs_call_put(spot, strike, T, rate, div_yield, sigma):
    """BSM European call and put with continuous dividend yield.

    Returns (call, put). At T = 0 it returns the intrinsic values.
    """
    S, K, T, r, q, s = np.broadcast_arrays(*map(np.asarray, (spot, strike, T, rate, div_yield, sigma)))
    S, K, T, r, q, s = (a.astype(float) for a in (S, K, T, r, q, s))
    with np.errstate(divide="ignore", invalid="ignore"):
        vol = s * np.sqrt(T)
        d1 = (np.log(S / K) + (r - q + 0.5 * s**2) * T) / vol
        d2 = d1 - vol
        call = S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        put = K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)
    expired = T <= 0
    call = np.where(expired, np.maximum(S - K, 0.0), call)
    put = np.where(expired, np.maximum(K - S, 0.0), put)
    if call.ndim == 0:
        return float(call), float(put)
    return call, put


def parity_gap(spot, strike, T, rate, div_yield):
    """Put-call parity: C - P = S e^{-qT} - K e^{-rT}. Does not depend on sigma."""
    return spot * np.exp(-div_yield * T) - strike * np.exp(-rate * T)


# ---------------------------------------------------------------------------
# Chooser option
# ---------------------------------------------------------------------------
def chooser_closed_form(spot, strike, choice_date, expiry, rate, div_yield, sigma):
    """Rubinstein (1991) simple chooser.

    V0 = C(S0, K, T2) + e^{-q tau} P(S0, K e^{-(r-q) tau}, T1), with tau = T2 - T1.

    The holder picks the call at T1 when C > P, which by put-call parity is the same as
    S_T1 > K e^{-(r-q) tau}. The second term is the value of that switch.
    """
    tau = np.asarray(expiry) - np.asarray(choice_date)
    call_T2, _ = bs_call_put(spot, strike, expiry, rate, div_yield, sigma)
    adj_strike = strike * np.exp(-(np.asarray(rate) - div_yield) * tau)
    _, put_T1 = bs_call_put(spot, adj_strike, choice_date, rate, div_yield, sigma)
    return call_T2 + np.exp(-np.asarray(div_yield) * tau) * put_T1


def switch_price(strike, choice_date, expiry, rate, div_yield):
    """T1 stock price at which the optimal holder is indifferent between call and put."""
    return strike * np.exp(-(rate - div_yield) * (expiry - choice_date))


def _choose_call(s1, strike, choice_date, expiry, rate, div_yield, rule):
    if rule == "optimal":
        return s1 > switch_price(strike, choice_date, expiry, rate, div_yield)
    if rule == "paper":
        return s1 > strike
    raise ValueError(f"rule must be one of {RULES}")


def chooser_quadrature(spot, strike, choice_date, expiry, rate, div_yield, sigma, rule="optimal", n_nodes=200):
    """Chooser value as e^{-r T1} E[value at T1], by numerical integration.

    At T1 the holder owns either a call or a put with tau = T2 - T1 left, valued with
    the BSM formula. With rule="optimal" this is max(call, put) and matches the closed
    form. With rule="paper" the holder takes the call whenever S_T1 > K.

    The integrand has a kink at the choice boundary, so I split the integral there and
    use Gauss-Legendre nodes on each side of the range z in [-12, 12] (z is the
    standard-normal shock to log S_T1). The truncated tails carry less than 1e-30 of
    probability.
    """
    S0, K, T1, T2, r, q, s = (float(v) for v in (spot, strike, choice_date, expiry, rate, div_yield, sigma))
    tau = T2 - T1
    if T1 <= 0:
        c, p = bs_call_put(S0, K, tau, r, q, s)
        take_call = _choose_call(S0, K, T1, T2, r, q, rule)
        return c if take_call else p
    m = np.log(S0) + (r - q - 0.5 * s**2) * T1
    v = s * np.sqrt(T1)
    kink = (np.log(switch_price(K, T1, T2, r, q) if rule == "optimal" else K) - m) / v
    lo, hi = -12.0, 12.0
    kink = min(max(kink, lo), hi)
    x, w = np.polynomial.legendre.leggauss(n_nodes)
    total = 0.0
    for a, b in ((lo, kink), (kink, hi)):
        if b <= a:
            continue
        z = 0.5 * (b - a) * x + 0.5 * (b + a)
        s1 = np.exp(m + v * z)
        c, p = bs_call_put(s1, K, tau, r, q, s)
        val = np.where(_choose_call(s1, K, T1, T2, r, q, rule), c, p)
        total += 0.5 * (b - a) * np.sum(w * val * norm.pdf(z))
    return float(np.exp(-r * T1) * total)


def simulate_two_step(spot, strike, choice_date, expiry, rate, div_yield, sigma,
                      n_paths=100_000, seed=0, rule="optimal", antithetic=False):
    """The paper's method: two GBM steps under the risk-neutral measure.

    S_T1 = S0 exp((r - q - sigma^2/2) T1 + sigma sqrt(T1) Z1)
    S_T2 = S_T1 exp((r - q - sigma^2/2) tau + sigma sqrt(tau) Z2)

    The holder chooses at T1 and receives the call or put payoff at T2.
    Returns a dict of arrays: s1, s2, call_chosen, payoff (undiscounted, at T2).
    """
    S0, K, T1, T2, r, q, s = (float(v) for v in (spot, strike, choice_date, expiry, rate, div_yield, sigma))
    tau = T2 - T1
    rng = np.random.default_rng(seed)
    n = n_paths // 2 if antithetic else n_paths
    z1, z2 = rng.standard_normal(n), rng.standard_normal(n)
    if antithetic:
        z1, z2 = np.concatenate([z1, -z1]), np.concatenate([z2, -z2])
    drift = r - q - 0.5 * s**2
    s1 = S0 * np.exp(drift * T1 + s * np.sqrt(T1) * z1)
    s2 = s1 * np.exp(drift * tau + s * np.sqrt(tau) * z2)
    call = _choose_call(s1, K, T1, T2, r, q, rule)
    payoff = np.where(call, np.maximum(s2 - K, 0.0), np.maximum(K - s2, 0.0))
    return {"s1": s1, "s2": s2, "call_chosen": call, "payoff": payoff, "antithetic": antithetic}


def chooser_monte_carlo(spot, strike, choice_date, expiry, rate, div_yield, sigma,
                        n_paths=100_000, seed=0, rule="optimal", antithetic=False) -> dict:
    """Monte Carlo chooser value with its standard error.

    With antithetic pairs the standard error is computed from the pair averages, which
    are independent, rather than from the correlated individual paths. For the chooser,
    antithetic pairs make the estimate noisier, not less noisy: the payoff is V-shaped
    (like a straddle), so a draw and its mirror image tend to pay off together and the
    pair averages are positively correlated. The default is therefore plain sampling.
    """
    sim = simulate_two_step(spot, strike, choice_date, expiry, rate, div_yield, sigma,
                            n_paths=n_paths, seed=seed, rule=rule, antithetic=antithetic)
    disc = np.exp(-float(rate) * float(expiry))
    pv = disc * sim["payoff"]
    if antithetic:
        h = len(pv) // 2
        units = 0.5 * (pv[:h] + pv[h:])
    else:
        units = pv
    value = float(units.mean())
    se = float(units.std(ddof=1) / np.sqrt(len(units)))
    return {
        "value": value,
        "se": se,
        "ci95": (value - 1.96 * se, value + 1.96 * se),
        "n_paths": int(len(pv)),
        "call_share": float(sim["call_chosen"].mean()),
        "zero_payoff_share": float((sim["payoff"] == 0).mean()),
        "rule": rule,
    }


def chooser_bounds(spot, strike, choice_date, expiry, rate, div_yield, sigma):
    """No-arbitrage bounds: max(C, P) <= chooser <= C + P (European, expiry T2)."""
    c, p = bs_call_put(spot, strike, expiry, rate, div_yield, sigma)
    return np.maximum(c, p), c + p


def implied_normals(s_start, s_end, dt, rate, div_yield, sigma):
    """Standard-normal draws implied by a simulated GBM step (for checking a table)."""
    return (np.log(np.asarray(s_end) / np.asarray(s_start)) - (rate - div_yield - 0.5 * sigma**2) * dt) / (sigma * np.sqrt(dt))


def price_all(inp: ChooserInputs, n_paths=1_000_000, seed=0, antithetic=False) -> dict:
    """Every method on one set of inputs, for tables and notebooks."""
    kw = inp.as_kwargs()
    call, put = bs_call_put(inp.spot, inp.strike, inp.expiry, inp.rate, inp.div_yield, inp.sigma)
    mc = chooser_monte_carlo(**kw, n_paths=n_paths, seed=seed, rule="optimal", antithetic=antithetic)
    mc_paper = chooser_monte_carlo(**kw, n_paths=n_paths, seed=seed, rule="paper", antithetic=antithetic)
    return {
        "closed_form": float(chooser_closed_form(**kw)),
        "quadrature": chooser_quadrature(**kw),
        "quadrature_paper_rule": chooser_quadrature(**kw, rule="paper"),
        "mc": mc,
        "mc_paper_rule": mc_paper,
        "european_call_T2": call,
        "european_put_T2": put,
        "straddle_T2": call + put,
        "switch_price": float(switch_price(inp.strike, inp.choice_date, inp.expiry, inp.rate, inp.div_yield)),
    }
