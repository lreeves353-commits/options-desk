"""Indicator helpers and directional scores for debit-spread strategies."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

# Relative-value baskets for pairs trading (subset of config universe).
SECTOR_GROUPS: dict[str, list[str]] = {
    "financials": ["XLF", "JPM"],
    "power": ["XLU", "CEG", "VST", "CCJ"],
    "defense": ["ITA", "LMT"],
    "ai_materials": ["AVGO", "FCX", "CCJ"],
}


def _hist(closes: pd.Series, asof: pd.Timestamp) -> pd.Series:
    # Fast path: caller already truncated the panel through asof.
    if len(closes) and closes.index[-1] <= asof:
        return closes
    return closes.loc[:asof]


def sma(series: pd.Series, window: int) -> float | None:
    if len(series) < window:
        return None
    vals = series.to_numpy(dtype=float, copy=False)[-window:]
    if not np.all(np.isfinite(vals)):
        return None
    v = float(vals.mean())
    return v if math.isfinite(v) else None


def rsi(series: pd.Series, period: int = 14) -> float | None:
    if len(series) < period + 1:
        return None
    # Only the last period+1 bars matter — avoid O(n) diff on full history.
    tail = series.iloc[-(period + 1) :].to_numpy(dtype=float, copy=False)
    if not np.all(np.isfinite(tail)):
        return None
    delta = np.diff(tail)
    if len(delta) < period:
        return None
    gains = np.clip(delta, 0.0, None)
    losses = np.clip(-delta, 0.0, None)
    avg_gain = float(gains[-period:].mean())
    avg_loss = float(losses[-period:].mean())
    if avg_loss <= 1e-12:
        return 100.0 if avg_gain > 0 else 50.0
    rs = avg_gain / avg_loss
    return float(100.0 - (100.0 / (1.0 + rs)))


def bollinger(
    series: pd.Series, period: int = 20, num_std: float = 2.0
) -> tuple[float, float, float] | None:
    if len(series) < period:
        return None
    window = series.to_numpy(dtype=float, copy=False)[-period:]
    if not np.all(np.isfinite(window)):
        return None
    mid = float(window.mean())
    std = float(window.std(ddof=0))
    if not math.isfinite(mid) or not math.isfinite(std):
        return None
    return mid - num_std * std, mid, mid + num_std * std


def realized_vol(series: pd.Series, window: int) -> float | None:
    if len(series) < window + 1:
        return None
    vals = series.to_numpy(dtype=float, copy=False)[-(window + 1) :]
    if vals.size < window + 1 or not np.all(np.isfinite(vals)) or np.any(vals <= 0):
        return None
    rets = np.diff(np.log(vals))
    if rets.size < window:
        return None
    return float(rets.std(ddof=0) * math.sqrt(252))


def lookback_return(series: pd.Series, lookback: int) -> float | None:
    if len(series) <= lookback:
        return None
    vals = series.to_numpy(dtype=float, copy=False)
    past = float(vals[-(lookback + 1)])
    now = float(vals[-1])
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
    """Within sector: call relative winner, put relative loser.

    Falls back to the full active universe when no predefined sector basket
    has enough members (custom ticker lists from the UI).
    """
    out: list[tuple[str, str, float]] = []
    used: set[str] = set()
    groups = list(SECTOR_GROUPS.items())
    # Custom books: treat the whole panel as one relative-value basket.
    if not any(sum(1 for s in members if s in panel.columns) >= 2 for _, members in groups):
        groups = [("universe", list(panel.columns))]

    for _group, members in groups:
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


def _iv_context(closes: pd.Series, asof: pd.Timestamp) -> tuple[float | None, float | None, float | None]:
    """Lazy import to avoid circular deps at module load.

    Returns (iv20, None, iv_rank). The mid fair-IV slot is unused by callers
    and skipped so we do not recompute a second realized-vol window.
    """
    from .options_metrics import current_iv_proxy, iv_rank

    hist = _hist(closes, asof)
    return current_iv_proxy(hist, 20), None, iv_rank(hist, 20, 252)


def iv_premium_signals(
    panel: pd.DataFrame,
    asof: pd.Timestamp,
    held: set[str],
    ivr_min: float = 50.0,
) -> list[tuple[str, str, str, float]]:
    """
    IV Rank > 50 → sell premium (credit spreads).
    Above 50 MA → put credit (bullish); below → call credit (bearish).
    Returns (symbol, spread_type, structure, score).
    """
    out: list[tuple[str, str, str, float]] = []
    for symbol in panel.columns:
        if symbol in held:
            continue
        hist = _hist(panel[symbol], asof)
        iv, _fair, rank = _iv_context(panel[symbol], asof)
        if iv is None or rank is None or rank < ivr_min:
            continue
        ma50 = sma(hist, 50)
        px = float(hist.iloc[-1])
        if ma50 is None:
            continue
        score = (rank - ivr_min) / 50.0 + iv
        if px >= ma50:
            out.append((symbol, "put", "credit", score))
        else:
            out.append((symbol, "call", "credit", score))
    return out


def probability_signals(
    panel: pd.DataFrame,
    asof: pd.Timestamp,
    held: set[str],
    ivr_min: float = 30.0,
) -> list[tuple[str, str, str, float]]:
    """
    Probability / delta selling: short ~0.20Δ credit spreads when IV isn't crushed.
    Bias put credit in uptrends, call credit in downtrends.
    """
    out: list[tuple[str, str, str, float]] = []
    for symbol in panel.columns:
        if symbol in held:
            continue
        hist = _hist(panel[symbol], asof)
        iv, _fair, rank = _iv_context(panel[symbol], asof)
        if iv is None or (rank is not None and rank < ivr_min):
            continue
        ma50 = sma(hist, 50)
        px = float(hist.iloc[-1])
        if ma50 is None:
            continue
        score = (rank or 40.0) / 100.0 + iv
        if px >= ma50:
            out.append((symbol, "put", "credit", score))
        else:
            out.append((symbol, "call", "credit", score))
    return out


def bear_market_signals(
    panel: pd.DataFrame,
    asof: pd.Timestamp,
    held: set[str],
    lookback: int = 20,
) -> list[tuple[str, str, str, float]]:
    """
    Below 200 MA + negative momentum + rising IV rank.
    Prefer call credit when IV rich; else bear put debit.
    """
    out: list[tuple[str, str, str, float]] = []
    for symbol in panel.columns:
        if symbol in held:
            continue
        hist = _hist(panel[symbol], asof)
        ma200 = sma(hist, 200)
        mom = lookback_return(hist, lookback)
        iv, _fair, rank = _iv_context(panel[symbol], asof)
        if ma200 is None or mom is None or iv is None or rank is None:
            continue
        px = float(hist.iloc[-1])
        if px >= ma200 or mom >= 0:
            continue
        # Rising IV proxy: short RV above fair / high IVR
        rising = rank >= 40.0
        if not rising:
            continue
        score = abs(mom) + rank / 100.0
        if rank >= 50.0:
            out.append((symbol, "call", "credit", score))
        else:
            out.append((symbol, "put", "debit", score))
    return out


def quant_scan_signals(
    panel: pd.DataFrame,
    asof: pd.Timestamp,
    held: set[str],
    lookback: int = 20,
) -> list[tuple[str, str, str, float]]:
    """
    Quant desk scan:
      Bullish  — above 200 MA, IVR < 30 → call debit
      Bearish  — below 200 MA, IVR > 50 → put debit (or call credit if very rich)
      Neutral  — IVR > 50, between MAs → put credit (IC wing)
    """
    out: list[tuple[str, str, str, float]] = []
    for symbol in panel.columns:
        if symbol in held:
            continue
        hist = _hist(panel[symbol], asof)
        ma50 = sma(hist, 50)
        ma200 = sma(hist, 200)
        iv, _fair, rank = _iv_context(panel[symbol], asof)
        mom = lookback_return(hist, lookback)
        if ma200 is None or iv is None or rank is None:
            continue
        px = float(hist.iloc[-1])

        if px > ma200 and rank < 30.0:
            score = (30.0 - rank) / 30.0 + max(mom or 0.0, 0.0)
            out.append((symbol, "call", "debit", score))
        elif px < ma200 and rank > 50.0:
            score = (rank - 50.0) / 50.0 + abs(min(mom or 0.0, 0.0))
            if rank >= 65.0:
                out.append((symbol, "call", "credit", score))
            else:
                out.append((symbol, "put", "debit", score))
        elif rank > 50.0 and ma50 is not None and min(ma50, ma200) <= px <= max(ma50, ma200):
            score = (rank - 50.0) / 50.0
            out.append((symbol, "put", "credit", score))
    return out
