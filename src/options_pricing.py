"""Black-Scholes pricing helpers for synthetic option backtests.

Uses math.erf / Acklam inv-norm instead of scipy for speed in tight loops.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

_SQRT2 = math.sqrt(2.0)
_SQRT2PI = math.sqrt(2.0 * math.pi)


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


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / _SQRT2))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / _SQRT2PI


def _norm_ppf(p: float) -> float:
    """Inverse standard normal (Acklam approximation)."""
    if p <= 0.0:
        return -math.inf
    if p >= 1.0:
        return math.inf
    if p == 0.5:
        return 0.0

    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614736e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )

    plow = 0.02425
    phigh = 1.0 - plow

    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (
            (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        )
    if p > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(
            (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        )

    q = p - 0.5
    r = q * q
    return (
        (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
        * q
        / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    )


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
        return float(spot * _norm_cdf(d1) - strike * math.exp(-r * t) * _norm_cdf(d2))
    return float(strike * math.exp(-r * t) * _norm_cdf(-d2) - spot * _norm_cdf(-d1))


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
        return float(_norm_cdf(d1))
    return float(_norm_cdf(d1) - 1.0)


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
    pdf = _norm_pdf(d1)
    first = -(spot * sigma * pdf) / (2.0 * math.sqrt(t))
    if right == "C":
        theta = first - r * strike * math.exp(-r * t) * _norm_cdf(d2)
    else:
        theta = first + r * strike * math.exp(-r * t) * _norm_cdf(-d2)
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
        return float(_norm_cdf(-d2))  # P(S_T < K)
    return float(_norm_cdf(d2))  # P(S_T > K) for puts


def strike_for_delta(
    spot: float,
    target_delta: float,
    dte: int,
    r: float,
    sigma: float,
    right: str = "C",
    step: float = 1.0,
) -> float:
    """Analytical strike for target |delta|, rounded to step."""
    if spot <= 0:
        raise ValueError("spot must be positive")

    step = max(float(step), 0.01)
    t = max(dte, 0) / 365.0
    target = min(max(abs(target_delta), 1e-4), 0.999)
    if t <= 0 or sigma <= 0:
        raw = spot
    else:
        if right == "C":
            d1 = _norm_ppf(target)
        else:
            # Put delta = N(d1) - 1 = -target  ⇒  N(d1) = 1 - target
            d1 = _norm_ppf(1.0 - target)
        # d1 = (ln(S/K) + (r + 0.5 σ²)t) / (σ√t)
        # K = S * exp(-d1 σ√t + (r + 0.5 σ²)t)
        raw = spot * math.exp(-d1 * sigma * math.sqrt(t) + (r + 0.5 * sigma * sigma) * t)

    k = round(raw / step) * step
    return float(max(k, step))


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
