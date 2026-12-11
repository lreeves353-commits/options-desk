"""Options dashboard metrics: IV rank, expected move, POP, fair-value edge."""

from __future__ import annotations

import math
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator

import numpy as np
import pandas as pd

from .options_pricing import bs_delta, bs_price, bs_theta, expected_move, probability_otm
from .signals import lookback_return, rsi, sma

# Optional backtest-wide cache: {symbol -> {iv20: ndarray, ivr: ndarray}, index: {ts->i}}
_IV_CACHE: ContextVar[dict[str, Any] | None] = ContextVar("iv_cache", default=None)


def _rolling_std_ann(log_ret: np.ndarray, window: int) -> np.ndarray:
    """Annualized rolling std of log returns; length len(log_ret), leading NaN."""
    n = len(log_ret)
    out = np.full(n, np.nan, dtype=float)
    if n < window:
        return out
    c1 = np.cumsum(log_ret)
    c2 = np.cumsum(log_ret * log_ret)
    i0 = np.arange(window - 1, n)
    start = i0 - (window - 1)
    s1 = c1[i0] - np.where(start > 0, c1[start - 1], 0.0)
    s2 = c2[i0] - np.where(start > 0, c2[start - 1], 0.0)
    mean = s1 / window
    var = np.maximum(s2 / window - mean * mean, 0.0)
    out[i0] = np.sqrt(var) * math.sqrt(252)
    return out


def build_iv_cache(panel: pd.DataFrame, window: int = 20, lookback: int = 252) -> dict[str, Any]:
    """Precompute IV proxy + IV rank for every symbol/date in a close panel."""
    index_map = {ts: i for i, ts in enumerate(panel.index)}
    by_sym: dict[str, dict[str, np.ndarray]] = {}
    for sym in panel.columns:
        vals = panel[sym].to_numpy(dtype=float, copy=False)
        n = len(vals)
        iv20 = np.full(n, np.nan, dtype=float)
        ivr = np.full(n, np.nan, dtype=float)
        if n < window + 1:
            by_sym[str(sym)] = {"iv20": iv20, "ivr": ivr}
            continue
        px = np.where(np.isfinite(vals) & (vals > 0), vals, np.nan)
        log_ret = np.diff(np.log(px))
        if not np.all(np.isfinite(log_ret)):
            # Rare gaps in aligned panels — fill with 0 for vol calc then mask.
            mask = np.isfinite(log_ret)
            filled = np.where(mask, log_ret, 0.0)
            vol = _rolling_std_ann(filled, window)
            # Invalidate windows that included a gap.
            bad = np.convolve((~mask).astype(float), np.ones(window), mode="full")[: len(vol)]
            vol[bad > 0] = np.nan
        else:
            vol = _rolling_std_ann(log_ret, window)
        iv20[1:] = vol

        # Rolling min/max via pandas (vectorized) for IV rank.
        s = pd.Series(iv20)
        roll = s.rolling(lookback, min_periods=30)
        lo = roll.min()
        hi = roll.max()
        cur = s
        with np.errstate(divide="ignore", invalid="ignore"):
            rank = (cur - lo) / (hi - lo) * 100.0
        rank = rank.where(hi > lo, 50.0).clip(0, 100)
        ivr[:] = rank.to_numpy(dtype=float)
        by_sym[str(sym)] = {"iv20": iv20, "ivr": ivr}
    return {"index": index_map, "symbols": by_sym}


@contextmanager
def iv_cache_context(panel: pd.DataFrame) -> Iterator[dict[str, Any]]:
    cache = build_iv_cache(panel)
    token = _IV_CACHE.set(cache)
    try:
        yield cache
    finally:
        _IV_CACHE.reset(token)


def _cache_lookup(closes: pd.Series, field: str) -> float | None:
    cache = _IV_CACHE.get()
    if not cache or not isinstance(closes, pd.Series) or closes.empty:
        return None
    sym = str(closes.name) if closes.name is not None else ""
    pack = cache["symbols"].get(sym)
    if not pack:
        return None
    ts = closes.index[-1]
    i = cache["index"].get(ts)
    if i is None:
        return None
    # Truncated panels share the same timestamps; index map is from full panel.
    v = pack[field][i]
    return float(v) if np.isfinite(v) else None


def realized_vol_series(closes: pd.Series, window: int = 20) -> pd.Series:
    """Rolling annualized realized vol from log returns."""
    log_ret = np.log(closes.astype(float)).diff()
    return log_ret.rolling(window).std(ddof=0) * math.sqrt(252)


def current_iv_proxy(closes: pd.Series, window: int = 20) -> float | None:
    """Use recent realized vol as a synthetic IV proxy (no options tape)."""
    if window == 20:
        cached = _cache_lookup(closes, "iv20")
        if cached is not None:
            return cached
    if isinstance(closes, pd.Series):
        vals = closes.to_numpy(dtype=float, copy=False)
    else:
        vals = np.asarray(closes, dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) < window + 1:
        return None
    tail = vals[-(window + 1) :]
    if np.any(tail <= 0):
        return None
    rets = np.diff(np.log(tail))
    if len(rets) < window:
        return None
    v = float(rets.std(ddof=0) * math.sqrt(252))
    return v if math.isfinite(v) and v > 0 else None


def iv_rank(closes: pd.Series, window: int = 20, lookback: int = 252) -> float | None:
    """
    IV Rank ≈ percentile of current RV vs trailing lookback of RV.
    0–100 scale. High = rich premiums (favor selling).
    """
    if window == 20 and lookback == 252:
        cached = _cache_lookup(closes, "ivr")
        if cached is not None:
            return cached
    if isinstance(closes, pd.Series):
        vals = closes.to_numpy(dtype=float, copy=False)
    else:
        vals = np.asarray(closes, dtype=float)
    vals = vals[np.isfinite(vals) & (vals > 0)]
    if len(vals) < window + 30:
        return None

    # Only need the last lookback rolling windows — avoid full-series pandas rolling.
    need = window + lookback
    if len(vals) > need + 1:
        vals = vals[-(need + 1) :]

    log_ret = np.diff(np.log(vals))
    n = len(log_ret)
    if n < window:
        return None

    vols = _rolling_std_ann(log_ret, window)
    vols = vols[np.isfinite(vols)]
    if len(vols) < 30:
        return None
    tail = vols[-lookback:] if len(vols) >= lookback else vols
    cur = float(tail[-1])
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
