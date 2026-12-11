"""Black-Scholes pricing helpers for synthetic option backtests."""

from __future__ import annotations

import math
from dataclasses import dataclass

from scipy.stats import norm


@dataclass(frozen=True)
class OptionQuote:
    symbol: str
    underlying: str
    right: str  # "C" or "P"
    strike: float
    dte: int
    mid: float
    bid: float
    ask: float
    delta: float
    iv: float


def _d1_d2(spot: float, strike: float, t: float, r: float, sigma: float) -> tuple[float, float]:
    if t <= 0 or sigma <= 0 or spot <= 0 or strike <= 0:
        return 0.0, 0.0
    vol_sqrt_t = sigma * math.sqrt(t)
    d1 = (math.log(spot / strike) + (r + 0.5 * sigma * sigma) * t) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    return d1, d2


def bs_price(
    spot: float,
    strike: float,
    dte: int,
    r: float,
    sigma: float,
    right: str = "C",
) -> float:
    """European Black-Scholes mid price. dte is calendar days."""
    t = max(dte, 0) / 365.0
    if t <= 0:
        intrinsic = max(spot - strike, 0.0) if right == "C" else max(strike - spot, 0.0)
        return float(intrinsic)

    d1, d2 = _d1_d2(spot, strike, t, r, sigma)
    if right == "C":
        return float(spot * norm.cdf(d1) - strike * math.exp(-r * t) * norm.cdf(d2))
    return float(strike * math.exp(-r * t) * norm.cdf(-d2) - spot * norm.cdf(-d1))


def bs_delta(
    spot: float,
    strike: float,
    dte: int,
    r: float,
    sigma: float,
    right: str = "C",
) -> float:
    t = max(dte, 0) / 365.0
    if t <= 0:
        if right == "C":
            return 1.0 if spot > strike else 0.0
        return -1.0 if spot < strike else 0.0

    d1, _ = _d1_d2(spot, strike, t, r, sigma)
    if right == "C":
        return float(norm.cdf(d1))
    return float(norm.cdf(d1) - 1.0)


def bs_theta(
    spot: float,
    strike: float,
    dte: int,
    r: float,
    sigma: float,
    right: str = "C",
) -> float:
    """Black–Scholes theta per calendar day (share basis, not ×100)."""
    t = max(dte, 0) / 365.0
    if t <= 0 or sigma <= 0 or spot <= 0 or strike <= 0:
        return 0.0
    d1, d2 = _d1_d2(spot, strike, t, r, sigma)
    pdf = norm.pdf(d1)
    first = -(spot * sigma * pdf) / (2.0 * math.sqrt(t))
    if right == "C":
        theta = first - r * strike * math.exp(-r * t) * norm.cdf(d2)
    else:
        theta = first + r * strike * math.exp(-r * t) * norm.cdf(-d2)
    return float(theta / 365.0)


def expected_move(spot: float, iv: float, days: int) -> float:
    """Market-maker style: S × IV × sqrt(days/365)."""
    if spot <= 0 or iv <= 0 or days <= 0:
        return 0.0
    return float(spot * iv * math.sqrt(days / 365.0))


def probability_otm(
    spot: float,
    strike: float,
    dte: int,
    r: float,
    sigma: float,
    right: str = "C",
) -> float:
    """Risk-neutral Prob(finish OTM). For short premium ≈ rough POP proxy."""
    t = max(dte, 0) / 365.0
    if t <= 0 or sigma <= 0 or spot <= 0 or strike <= 0:
        if right == "C":
            return 1.0 if spot < strike else 0.0
        return 1.0 if spot > strike else 0.0
    _, d2 = _d1_d2(spot, strike, t, r, sigma)
    if right == "C":
        return float(norm.cdf(-d2))  # P(S_T < K)
    return float(norm.cdf(d2))  # P(S_T > K) for puts


def strike_for_delta(
    spot: float,
    target_delta: float,
    dte: int,
    r: float,
    sigma: float,
    right: str = "C",
    step: float = 1.0,
) -> float:
    """Find nearest strike (rounded to step) whose delta is closest to target."""
    if spot <= 0:
        raise ValueError("spot must be positive")

    # Search a wide band around spot.
    lo = max(step, math.floor(spot * 0.7 / step) * step)
    hi = math.ceil(spot * 1.3 / step) * step
    best_k = round(spot / step) * step
    best_err = float("inf")

    k = lo
    while k <= hi + 1e-9:
        d = abs(bs_delta(spot, k, dte, r, sigma, right))
        err = abs(d - abs(target_delta))
        if err < best_err:
            best_err = err
            best_k = k
        k += step
    return float(best_k)


def make_quote(
    underlying: str,
    spot: float,
    strike: float,
    dte: int,
    r: float,
    sigma: float,
    right: str,
    spread_pct: float,
) -> OptionQuote:
    mid = max(bs_price(spot, strike, dte, r, sigma, right), 0.01)
    half = mid * spread_pct / 2.0
    delta = bs_delta(spot, strike, dte, r, sigma, right)
    return OptionQuote(
        symbol=f"{underlying}{dte}{right}{strike:.0f}",
        underlying=underlying,
        right=right,
        strike=strike,
        dte=dte,
        mid=mid,
        bid=max(mid - half, 0.01),
        ask=mid + half,
        delta=delta,
        iv=sigma,
    )