"""MIDAS (volume-weighted support/resistance) helpers for daily charts."""

from __future__ import annotations

import numpy as np
import pandas as pd


def midas_curve_from_anchor(close: pd.Series, volume: pd.Series, anchor_idx: int) -> pd.Series:
    """VWAP-style MIDAS curve from an anchor bar index."""
    n = len(close)
    out = np.full(n, np.nan, dtype=float)
    if anchor_idx < 0 or anchor_idx >= n:
        return pd.Series(out, index=close.index)

    px = close.to_numpy(dtype=float, copy=False)
    vol = volume.to_numpy(dtype=float, copy=False)
    cum_pv = 0.0
    cum_v = 0.0
    last = np.nan
    for i in range(anchor_idx, n):
        v = vol[i]
        if not np.isfinite(v) or v <= 0:
            v = 1.0
        p = px[i]
        if not np.isfinite(p) or p <= 0:
            out[i] = last
            continue
        cum_pv += p * v
        cum_v += v
        last = cum_pv / cum_v if cum_v > 0 else np.nan
        out[i] = last
    return pd.Series(out, index=close.index)


def find_swing_low_anchor(close: pd.Series, lookback: int = 60) -> int:
    hist = close.dropna()
    if len(hist) < max(lookback, 10):
        return 0
    window = hist.iloc[-(lookback + 1) : -1]
    if window.empty:
        return max(len(hist) - lookback, 0)
    return int(close.index.get_loc(window.idxmin()))


def find_swing_high_anchor(close: pd.Series, lookback: int = 60) -> int:
    hist = close.dropna()
    if len(hist) < max(lookback, 10):
        return 0
    window = hist.iloc[-(lookback + 1) : -1]
    if window.empty:
        return max(len(hist) - lookback, 0)
    return int(close.index.get_loc(window.idxmax()))


def midas_support_bounce_score(
    close: pd.Series,
    volume: pd.Series,
    lookback: int = 60,
    touch_pct: float = 0.015,
) -> float | None:
    """Bullish: bounce off MIDAS support → call spreads."""
    if len(close) < max(lookback, 15):
        return None
    # Only need recent lookback window — full-history MIDAS rebuilds are O(n²).
    close = close.iloc[-(lookback + 5) :].dropna()
    volume = volume.reindex(close.index).fillna(0.0)
    if len(close) < max(lookback, 15):
        return None

    curve = midas_curve_from_anchor(close, volume, find_swing_low_anchor(close, lookback))
    if len(curve.dropna()) < 5:
        return None

    c0, c1 = float(close.iloc[-1]), float(close.iloc[-2])
    m0, m1 = float(curve.iloc[-1]), float(curve.iloc[-2])
    if not all(np.isfinite(x) for x in (c0, c1, m0, m1)) or m0 <= 0 or m1 <= 0:
        return None

    near = abs(c1 - m1) / m1 <= touch_pct or c1 <= m1 * (1 + touch_pct)
    turn_up = c0 > c1 and c0 >= m0
    holds = c0 >= m0 * (1 - touch_pct * 0.5)
    if not (near and turn_up and holds):
        return None

    bounce = (c0 - c1) / c1
    proximity = 1.0 - min(abs(c1 - m1) / m1, touch_pct) / touch_pct
    return float(bounce * 100.0 + proximity)


def midas_resistance_reject_score(
    close: pd.Series,
    volume: pd.Series,
    lookback: int = 60,
    touch_pct: float = 0.015,
) -> float | None:
    """Bearish: reject off MIDAS resistance → put spreads."""
    if len(close) < max(lookback, 15):
        return None
    close = close.iloc[-(lookback + 5) :].dropna()
    volume = volume.reindex(close.index).fillna(0.0)
    if len(close) < max(lookback, 15):
        return None

    curve = midas_curve_from_anchor(close, volume, find_swing_high_anchor(close, lookback))
    if len(curve.dropna()) < 5:
        return None

    c0, c1 = float(close.iloc[-1]), float(close.iloc[-2])
    m0, m1 = float(curve.iloc[-1]), float(curve.iloc[-2])
    if not all(np.isfinite(x) for x in (c0, c1, m0, m1)) or m0 <= 0 or m1 <= 0:
        return None

    near = abs(c1 - m1) / m1 <= touch_pct or c1 >= m1 * (1 - touch_pct)
    turn_down = c0 < c1 and c0 <= m0
    holds = c0 <= m0 * (1 + touch_pct * 0.5)
    if not (near and turn_down and holds):
        return None

    drop = (c1 - c0) / c1
    proximity = 1.0 - min(abs(c1 - m1) / m1, touch_pct) / touch_pct
    return float(drop * 100.0 + proximity)


# Back-compat alias
midas_bounce_score = midas_support_bounce_score
