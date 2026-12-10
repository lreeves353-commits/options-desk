"""MIDAS (volume-weighted support) helpers for daily charts."""

from __future__ import annotations

import numpy as np
import pandas as pd


def midas_support_from_anchor(close: pd.Series, volume: pd.Series, anchor_idx: int) -> pd.Series:
    """
    Classic MIDAS support curve from an anchor bar index.
    Uses close as price proxy and cumulative volume from the anchor.
    """
    n = len(close)
    out = np.full(n, np.nan, dtype=float)
    if anchor_idx < 0 or anchor_idx >= n:
        return pd.Series(out, index=close.index)

    cum_pv = 0.0
    cum_v = 0.0
    for i in range(anchor_idx, n):
        v = float(volume.iloc[i])
        if not np.isfinite(v) or v <= 0:
            v = 1.0
        px = float(close.iloc[i])
        if not np.isfinite(px) or px <= 0:
            out[i] = out[i - 1] if i > anchor_idx else np.nan
            continue
        cum_pv += px * v
        cum_v += v
        out[i] = cum_pv / cum_v if cum_v > 0 else np.nan
    return pd.Series(out, index=close.index)


def find_swing_low_anchor(close: pd.Series, lookback: int = 60) -> int:
    """Anchor at the lowest close in the lookback window (excluding the last bar)."""
    hist = close.dropna()
    if len(hist) < max(lookback, 10):
        return 0
    window = hist.iloc[-(lookback + 1) : -1]
    if window.empty:
        return max(len(hist) - lookback, 0)
    # Position in the full series
    anchor_label = window.idxmin()
    return int(close.index.get_loc(anchor_label))


def midas_bounce_score(
    close: pd.Series,
    volume: pd.Series,
    lookback: int = 60,
    touch_pct: float = 0.015,
) -> float | None:
    """
    Positive score if the latest bar looks like a bounce off MIDAS support.
    Returns None when no signal.
    """
    close = close.dropna()
    volume = volume.reindex(close.index).fillna(0.0)
    if len(close) < max(lookback, 15):
        return None

    anchor = find_swing_low_anchor(close, lookback=lookback)
    curve = midas_support_from_anchor(close, volume, anchor)
    if len(curve.dropna()) < 5:
        return None

    c0 = float(close.iloc[-1])
    c1 = float(close.iloc[-2])
    m0 = float(curve.iloc[-1])
    m1 = float(curve.iloc[-2])
    if not all(np.isfinite(x) for x in (c0, c1, m0, m1)) or m0 <= 0 or m1 <= 0:
        return None

    # Prior bar tagged/near support; current bar turns up and holds above support.
    near_support = abs(c1 - m1) / m1 <= touch_pct or c1 <= m1 * (1 + touch_pct)
    turned_up = c0 > c1 and c0 >= m0
    not_broken = c0 >= m0 * (1 - touch_pct * 0.5)
    if not (near_support and turned_up and not_broken):
        return None

    bounce = (c0 - c1) / c1
    proximity = 1.0 - min(abs(c1 - m1) / m1, touch_pct) / touch_pct
    return float(bounce * 100.0 + proximity)
