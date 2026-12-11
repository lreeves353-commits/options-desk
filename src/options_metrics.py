"""Options dashboard metrics: IV rank, expected move, POP, fair-value edge."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from .options_pricing import bs_delta, bs_price, bs_theta, expected_move, probability_otm
from .signals import lookback_return, rsi, sma


def realized_vol_series(closes: pd.Series, window: int = 20) -> pd.Series:
    """Rolling annualized realized vol from log returns."""
    log_ret = np.log(closes.astype(float)).diff()
    return log_ret.rolling(window).std(ddof=0) * math.sqrt(252)


def current_iv_proxy(closes: pd.Series, window: int = 20) -> float | None:
    """Use recent realized vol as a synthetic IV proxy (no options tape)."""
    hist = closes.dropna()
    if len(hist) < window + 2:
        return None
    series = realized_vol_series(hist, window).dropna()
    if series.empty:
        return None
    v = float(series.iloc[-1])
    return v if math.isfinite(v) and v > 0 else None


def iv_rank(closes: pd.Series, window: int = 20, lookback: int = 252) -> float | None:
    """
    IV Rank ≈ percentile of current RV vs trailing lookback of RV.
    0–100 scale. High = rich premiums (favor selling).
    """
    hist = closes.dropna()
    need = window + lookback + 2
    if len(hist) < need:
        # Fall back to whatever history we have.
        if len(hist) < window + 30:
            return None
    series = realized_vol_series(hist, window).dropna()
    if len(series) < 30:
        return None
    tail = series.iloc[-lookback:] if len(series) >= lookback else series
    cur = float(tail.iloc[-1])
    lo = float(tail.min())
    hi = float(tail.max())
    if not math.isfinite(cur) or hi <= lo:
        return 50.0
    return float(max(0.0, min(100.0, (cur - lo) / (hi - lo) * 100.0)))


def fair_value_edge(
    spot: float,
    strike: float,
    dte: int,
    r: float,
    market_iv: float,
    fair_iv: float,
    right: str = "C",
) -> dict[str, float]:
    """
    Compare synthetic 'market' price (short-term IV) vs theoretical (longer HV).
    market > theoretical → overpriced (favor selling premium)
    market < theoretical → underpriced (favor buying premium)
    """
    market_mid = bs_price(spot, strike, dte, r, market_iv, right)
    theo_mid = bs_price(spot, strike, dte, r, fair_iv, right)
    edge = market_mid - theo_mid
    edge_pct = edge / theo_mid if theo_mid > 1e-6 else 0.0
    return {
        "market_mid": float(market_mid),
        "theo_mid": float(theo_mid),
        "edge": float(edge),
        "edge_pct": float(edge_pct),
        "overpriced": 1.0 if edge > 0 else 0.0,
    }


def build_symbol_dashboard(
    symbol: str,
    closes: pd.Series,
    asof: pd.Timestamp | None = None,
    dte: int = 30,
    r: float = 0.045,
    sell_delta: float = 0.20,
) -> dict[str, Any] | None:
    """Eight core metrics for the options desk scan."""
    hist = closes.loc[:asof].dropna() if asof is not None else closes.dropna()
    if len(hist) < 60:
        return None
    spot = float(hist.iloc[-1])
    if spot <= 0:
        return None

    iv = current_iv_proxy(hist, 20)
    fair = current_iv_proxy(hist, 60) or iv
    rank = iv_rank(hist, 20, 252)
    if iv is None:
        return None

    ma50 = sma(hist, 50)
    ma200 = sma(hist, 200)
    rsi14 = rsi(hist, 14)
    mom20 = lookback_return(hist, 20)
    em = expected_move(spot, iv, dte)

    # Reference short put ~0.20Δ for POP / theta / delta display
    from .options_pricing import strike_for_delta

    step = 1.0 if spot >= 50 else 0.5
    short_k = strike_for_delta(spot, sell_delta, dte, r, iv, "P", step)
    delta = bs_delta(spot, short_k, dte, r, iv, "P")
    theta = bs_theta(spot, short_k, dte, r, iv, "P")
    potm = probability_otm(spot, short_k, dte, r, iv, "P")
    # Approx POP for short put credit ≈ Prob OTM
    pop = potm
    edge = fair_value_edge(spot, short_k, dte, r, iv, fair or iv, "P")

    trend = "neutral"
    if ma200 and spot > ma200:
        trend = "bullish"
    elif ma200 and spot < ma200:
        trend = "bearish"

    return {
        "symbol": symbol,
        "spot": round(spot, 2),
        "iv_rank": None if rank is None else round(rank, 1),
        "iv": round(iv * 100.0, 1),
        "fair_iv": None if fair is None else round(fair * 100.0, 1),
        "delta": round(delta, 3),
        "theta": round(theta, 4),
        "pop_pct": round(pop * 100.0, 1),
        "expected_move": round(em, 2),
        "ma50": None if ma50 is None else round(ma50, 2),
        "ma200": None if ma200 is None else round(ma200, 2),
        "rsi": None if rsi14 is None else round(rsi14, 1),
        "mom20_pct": None if mom20 is None else round(mom20 * 100.0, 2),
        "edge_pct": round(edge["edge_pct"] * 100.0, 2),
        "overpriced": bool(edge["overpriced"]),
        "trend": trend,
        "ref_strike": short_k,
        "dte": dte,
    }


def universe_dashboard(
    panel: pd.DataFrame,
    asof: pd.Timestamp | None = None,
    dte: int = 30,
    r: float = 0.045,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    ts = asof if asof is not None else panel.index[-1]
    for symbol in panel.columns:
        row = build_symbol_dashboard(symbol, panel[symbol], ts, dte, r)
        if row:
            rows.append(row)
    rows.sort(key=lambda x: (x.get("iv_rank") is None, -(x.get("iv_rank") or 0)))
    return rows
