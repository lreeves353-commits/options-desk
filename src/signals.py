"""Indicator helpers and directional scores for debit-spread strategies."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

# Relative-value baskets for pairs trading (subset of config universe).
SECTOR_GROUPS: dict[str, list[str]] = {
    "mega_tech": ["AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "TSLA"],
    "index": ["SPY", "QQQ", "IWM"],
}


def _hist(closes: pd.Series, asof: pd.Timestamp) -> pd.Series:
    return closes.loc[:asof].dropna()


def sma(series: pd.Series, window: int) -> float | None:
    if len(series) < window:
        return None
    v = float(series.iloc[-window:].mean())
    return v if math.isfinite(v) else None


def rsi(series: pd.Series, period: int = 14) -> float | None:
    if len(series) < period + 1:
        return None
    delta = series.diff().dropna()
    if len(delta) < period:
        return None
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = float(gain.iloc[-period:].mean())
    avg_loss = float(loss.iloc[-period:].mean())
    if avg_loss <= 1e-12:
        return 100.0 if avg_gain > 0 else 50.0
    rs = avg_gain / avg_loss
    return float(100.0 - (100.0 / (1.0 + rs)))


def bollinger(
    series: pd.Series, period: int = 20, num_std: float = 2.0
) -> tuple[float, float, float] | None:
    if len(series) < period:
        return None
    window = series.iloc[-period:]
    mid = float(window.mean())
    std = float(window.std(ddof=0))
    if not math.isfinite(mid) or not math.isfinite(std):
        return None
    return mid - num_std * std, mid, mid + num_std * std


def realized_vol(series: pd.Series, window: int) -> float | None:
    if len(series) < window + 1:
        return None
    rets = np.log(series.iloc[-(window + 1) :].astype(float)).diff().dropna()
    if len(rets) < window:
        return None
    return float(rets.std(ddof=0) * math.sqrt(252))


def lookback_return(series: pd.Series, lookback: int) -> float | None:
    if len(series) <= lookback:
        return None
    past = float(series.iloc[-(lookback + 1)])
    now = float(series.iloc[-1])
    if past <= 0 or not math.isfinite(past) or not math.isfinite(now):
        return None
    return now / past - 1.0


def trend_biases(
    closes: pd.Series,
    asof: pd.Timestamp,
    ma_fast: int = 50,
    ma_slow: int = 200,
) -> list[tuple[str, float]]:
    """50/200 MA stack: uptrend → calls, downtrend → puts."""
    hist = _hist(closes, asof)
    fast = sma(hist, ma_fast)
    slow = sma(hist, ma_slow)
    if fast is None or slow is None or slow <= 0:
        return []
    px = float(hist.iloc[-1])
    stack = (fast / slow) - 1.0
    stretch = (px / fast) - 1.0
    out: list[tuple[str, float]] = []
    if px > fast > slow:
        out.append(("call", abs(stack) + max(stretch, 0.0)))
    elif px < fast < slow:
        out.append(("put", abs(stack) + max(-stretch, 0.0)))
    return out


def mean_reversion_biases(
    closes: pd.Series,
    asof: pd.Timestamp,
    rsi_period: int = 14,
    rsi_oversold: float = 30.0,
    rsi_overbought: float = 70.0,
    bb_period: int = 20,
    bb_std: float = 2.0,
) -> list[tuple[str, float]]:
    """Oversold bounce → calls; overbought fade → puts."""
    hist = _hist(closes, asof)
    r = rsi(hist, rsi_period)
    bands = bollinger(hist, bb_period, bb_std)
    if r is None or bands is None:
        return []
    lower, mid, upper = bands
    px = float(hist.iloc[-1])
    if mid <= 0:
        return []
    out: list[tuple[str, float]] = []
    if r <= rsi_oversold and px <= lower:
        score = (rsi_oversold - r) / max(rsi_oversold, 1.0) + max((lower - px) / mid, 0.0)
        out.append(("call", score))
    if r >= rsi_overbought and px >= upper:
        score = (r - rsi_overbought) / max(100.0 - rsi_overbought, 1.0) + max(
            (px - upper) / mid, 0.0
        )
        out.append(("put", score))
    return out


def volatility_biases(
    closes: pd.Series,
    asof: pd.Timestamp,
    vol_short: int = 10,
    vol_long: int = 60,
    vol_ratio_threshold: float = 1.4,
    ret_lookback: int = 5,
) -> list[tuple[str, float]]:
    """Vol expansion + direction: fear selloff → puts; expansion upside → calls."""
    hist = _hist(closes, asof)
    short = realized_vol(hist, vol_short)
    long = realized_vol(hist, vol_long)
    ret = lookback_return(hist, ret_lookback)
    if short is None or long is None or long <= 1e-8 or ret is None:
        return []
    ratio = short / long
    if ratio < vol_ratio_threshold:
        return []
    score = (ratio - 1.0) + abs(ret)
    if ret < 0:
        return [("put", score)]
    return [("call", score)]


def quant_momentum_signals(
    panel: pd.DataFrame,
    asof: pd.Timestamp,
    held: set[str],
    lookback: int = 60,
    top_frac: float = 0.3,
) -> list[tuple[str, str, float]]:
    """Rank universe; call strongest, put weakest. Returns (symbol, type, score)."""
    ranks: list[tuple[str, float]] = []
    for symbol in panel.columns:
        if symbol in held:
            continue
        hist = _hist(panel[symbol], asof)
        ret = lookback_return(hist, lookback)
        if ret is None:
            continue
        ranks.append((symbol, ret))
    if len(ranks) < 2:
        return []
    ranks.sort(key=lambda x: x[1], reverse=True)
    n = max(1, int(math.ceil(len(ranks) * top_frac)))
    out: list[tuple[str, str, float]] = []
    for symbol, ret in ranks[:n]:
        if ret > 0:
            out.append((symbol, "call", abs(ret)))
    for symbol, ret in ranks[-n:]:
        if ret < 0:
            out.append((symbol, "put", abs(ret)))
    return out


def pairs_signals(
    panel: pd.DataFrame,
    asof: pd.Timestamp,
    held: set[str],
    lookback: int = 20,
    min_spread: float = 0.05,
) -> list[tuple[str, str, float]]:
    """Within sector: call relative winner, put relative loser."""
    out: list[tuple[str, str, float]] = []
    used: set[str] = set()
    for _group, members in SECTOR_GROUPS.items():
        available: list[tuple[str, float]] = []
        for symbol in members:
            if symbol not in panel.columns or symbol in held or symbol in used:
                continue
            hist = _hist(panel[symbol], asof)
            ret = lookback_return(hist, lookback)
            if ret is None:
                continue
            available.append((symbol, ret))
        if len(available) < 2:
            continue
        available.sort(key=lambda x: x[1], reverse=True)
        best_sym, best_ret = available[0]
        worst_sym, worst_ret = available[-1]
        spread = best_ret - worst_ret
        if spread < min_spread:
            continue
        out.append((best_sym, "call", spread))
        out.append((worst_sym, "put", spread))
        used.add(best_sym)
        used.add(worst_sym)
    return out
