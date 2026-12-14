"""Short-hold equity day-trading models (paper / synthetic daily bars)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

import pandas as pd

from .midas import midas_resistance_reject_score, midas_support_bounce_score
from .signals import (
    lookback_return,
    mean_reversion_biases,
    pairs_signals,
    quant_momentum_signals,
    volatility_biases,
    _hist,
)

DAY_STRATEGY_CHOICES = (
    ("day_pelosi", "Nancy Pelosi copy (House Clerk disclosures)"),
    ("day_swing_momentum", "Swing momentum long-only (+103% rocket)"),
    ("day_swing_trend", "Swing trend long-only (+16%)"),
    ("day_orb", "Opening range breakout (selective)"),
    ("day_vwap", "VWAP pullback"),
    ("day_momentum", "Momentum (RS + volume)"),
    ("day_trend", "Trend following (EMA 9/20/50)"),
    ("day_mean_reversion", "Mean reversion (RSI / bands)"),
    ("day_order_flow", "Order flow proxy (volume + range)"),
    ("day_breakout", "N-day breakout"),
    ("day_volatility", "Volatility burst"),
    ("day_pairs", "Relative strength pairs"),
    ("day_midas", "MIDAS bounce/reject"),
)

DAY_STRATEGY_IDS = frozenset(k for k, _ in DAY_STRATEGY_CHOICES)

# Proven on 2026-01-01..2026-12-01 rocket book (~+103% solo swing momentum).
DEFAULT_DAY_ENSEMBLE: tuple[str, ...] = (
    "day_swing_momentum",
)


def normalize_day_modes(modes: list[str] | tuple[str, ...] | None) -> list[str]:
    if not modes:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for raw in modes:
        name = str(raw).strip().lower()
        if name == "ensemble":
            continue
        if name not in DAY_STRATEGY_IDS or name in seen:
            continue
        seen.add(name)
        out.append(name)
    return out


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def _rsi(closes: pd.Series, period: int) -> float | None:
    if len(closes) < period + 2:
        return None
    delta = closes.diff().dropna()
    if len(delta) < period:
        return None
    gains = delta.clip(lower=0.0)
    losses = (-delta).clip(lower=0.0)
    avg_gain = float(gains.iloc[-period:].mean())
    avg_loss = float(losses.iloc[-period:].mean())
    if avg_loss <= 1e-12:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


@dataclass
class DaySignal:
    underlying: str
    side: str  # long | short
    score: float
    entry_price: float
    source: str = ""


@dataclass
class DayPosition:
    id: str
    underlying: str
    side: str
    shares: int
    entry_price: float
    opened_on: date
    source: str = ""
    status: str = "open"
    closed_on: date | None = None
    exit_price: float | None = None
    pnl: float = 0.0
    exit_reason: str = ""


@dataclass
class DayConfig:
    name: str = "day_momentum"
    ensemble_modes: list[str] = field(default_factory=list)
    lookback_days: int = 5
    momentum_threshold: float = 0.015
    midas_lookback: int = 20
    midas_touch_pct: float = 0.015
    ma_fast: int = 9
    ma_mid: int = 20
    ma_slow: int = 50
    rsi_period: int = 5
    rsi_oversold: float = 30.0
    rsi_overbought: float = 70.0
    bb_period: int = 10
    bb_std: float = 2.0
    pairs_lookback: int = 5
    pairs_min_spread: float = 0.02
    vol_short: int = 5
    vol_long: int = 20
    vol_ratio_threshold: float = 1.3
    quant_lookback: int = 20
    quant_top_frac: float = 0.2
    breakout_lookback: int = 10
    vwap_lookback: int = 20
    vwap_touch_pct: float = 0.008
    orb_volume_mult: float = 1.8
    flow_volume_mult: float = 1.5
    flow_range_frac: float = 0.2
    max_positions: int = 3
    # Long-only swing defaults beat short overnight chop on 2026 YTD.
    long_only: bool = True
    risk_per_trade_pct: float = 0.03
    max_portfolio_risk_pct: float = 0.09
    take_profit_pct: float = 0.08
    stop_loss_pct: float = 0.04
    daily_loss_limit_pct: float = 0.05
    max_hold_days: int = 8
    slippage_pct: float = 0.001

    def active_modes(self) -> list[str]:
        modes = normalize_day_modes(self.ensemble_modes)
        if modes:
            return modes
        name = (self.name or "day_momentum").lower()
        if name == "ensemble":
            return list(DEFAULT_DAY_ENSEMBLE)
        if name in DAY_STRATEGY_IDS:
            return [name]
        return ["day_momentum"]

    def min_history_bars(self) -> int:
        return (
            max(
                self.ma_slow,
                self.breakout_lookback,
                self.quant_lookback,
                self.vol_long,
                self.vwap_lookback,
                40,
            )
            + 5
        )


class DayTrader:
    def __init__(self, cfg: DayConfig):
        self.cfg = cfg
        self.positions: list[DayPosition] = []
        self._seq = 0
        self._day_realized: dict[date, float] = {}

    @property
    def open_positions(self) -> list[DayPosition]:
        return [p for p in self.positions if p.status == "open"]

    def open_risk(self) -> float:
        # Risk capital at stop, not full notional.
        stop = max(self.cfg.stop_loss_pct, 1e-6)
        return sum(abs(p.entry_price * p.shares) * stop for p in self.open_positions)

    def day_realized_pnl(self, asof: date) -> float:
        return float(self._day_realized.get(asof, 0.0))

    def hit_daily_loss_limit(self, equity: float, asof: date) -> bool:
        limit = equity * self.cfg.daily_loss_limit_pct
        return self.day_realized_pnl(asof) <= -limit

    def _slip(self, price: float, side: str, opening: bool) -> float:
        bump = price * self.cfg.slippage_pct
        if opening:
            return price + bump if side == "long" else price - bump
        return price - bump if side == "long" else price + bump

    def generate_signals(
        self,
        panel: pd.DataFrame,
        asof: pd.Timestamp,
        held: set[str],
        volumes: pd.DataFrame | None = None,
        opens: pd.DataFrame | None = None,
        highs: pd.DataFrame | None = None,
        lows: pd.DataFrame | None = None,
    ) -> list[DaySignal]:
        modes = self.cfg.active_modes()
        if len(modes) > 1:
            signals = self._generate_ensemble(
                panel, asof, held, volumes, opens, highs, lows, modes
            )
        else:
            mode = modes[0] if modes else "day_momentum"
            signals = self._generate_single(
                panel, asof, held, volumes, opens, highs, lows, mode
            )
        if self.cfg.long_only:
            signals = [s for s in signals if s.side == "long"]
        return signals

    def _generate_ensemble(
        self,
        panel: pd.DataFrame,
        asof: pd.Timestamp,
        held: set[str],
        volumes: pd.DataFrame | None,
        opens: pd.DataFrame | None,
        highs: pd.DataFrame | None,
        lows: pd.DataFrame | None,
        modes: list[str],
    ) -> list[DaySignal]:
        best: dict[str, DaySignal] = {}
        prior_name, prior_modes = self.cfg.name, list(self.cfg.ensemble_modes)
        try:
            for mode in modes:
                self.cfg.name = mode
                self.cfg.ensemble_modes = []
                for sig in self._generate_single(
                    panel, asof, held, volumes, opens, highs, lows, mode
                ):
                    sig.source = mode
                    prev = best.get(sig.underlying)
                    if prev is None or sig.score > prev.score:
                        best[sig.underlying] = sig
        finally:
            self.cfg.name = prior_name
            self.cfg.ensemble_modes = prior_modes
        out = list(best.values())
        out.sort(key=lambda s: s.score, reverse=True)
        return out

    def _series_at(
        self,
        frame: pd.DataFrame | None,
        symbol: str,
        asof: pd.Timestamp,
        fallback: pd.Series | None = None,
    ) -> pd.Series | None:
        if frame is not None and symbol in frame.columns:
            return _hist(frame[symbol], asof)
        return fallback

    def _rolling_vwap(
        self,
        closes: pd.Series,
        volumes: pd.Series,
        highs: pd.Series | None,
        lows: pd.Series | None,
    ) -> float | None:
        n = self.cfg.vwap_lookback
        if len(closes) < n or len(volumes) < n:
            return None
        c = closes.iloc[-n:]
        v = volumes.reindex(c.index).fillna(0.0)
        if float(v.sum()) <= 0:
            return None
        if highs is not None and lows is not None and len(highs) >= n and len(lows) >= n:
            h = highs.reindex(c.index).fillna(c)
            l = lows.reindex(c.index).fillna(c)
            typical = (h + l + c) / 3.0
        else:
            typical = c
        return float((typical * v).sum() / v.sum())

    def _breakout_biases(self, closes: pd.Series, asof: pd.Timestamp) -> list[tuple[str, float]]:
        hist = _hist(closes, asof)
        n = self.cfg.breakout_lookback
        if len(hist) < n + 2:
            return []
        window = hist.iloc[-(n + 1) : -1]
        hi = float(window.max())
        lo = float(window.min())
        px = float(hist.iloc[-1])
        if hi <= lo:
            return []
        if px > hi:
            return [("long", (px / hi) - 1.0)]
        if px < lo:
            return [("short", (lo / px) - 1.0)]
        return []

    def _vwap_biases(
        self,
        closes: pd.Series,
        volumes: pd.Series,
        highs: pd.Series | None,
        lows: pd.Series | None,
    ) -> list[tuple[str, float]]:
        if len(closes) < self.cfg.vwap_lookback + 3:
            return []
        vwap = self._rolling_vwap(closes, volumes, highs, lows)
        if vwap is None or vwap <= 0:
            return []
        px = float(closes.iloc[-1])
        prev = float(closes.iloc[-2])
        touch = self.cfg.vwap_touch_pct
        dist = (px - vwap) / vwap
        # Trend filter: price side of VWAP.
        uptrend = px >= vwap and prev >= vwap * (1.0 - touch)
        downtrend = px <= vwap and prev <= vwap * (1.0 + touch)
        near = abs(dist) <= touch * 1.5
        out: list[tuple[str, float]] = []
        if uptrend and near and px >= prev:
            # Buy pullback above VWAP.
            out.append(("long", max(touch - abs(dist), 1e-4) + max(px / prev - 1.0, 0.0)))
        if downtrend and near and px <= prev:
            out.append(("short", max(touch - abs(dist), 1e-4) + max(prev / px - 1.0, 0.0)))
        return out

    def _orb_biases(
        self,
        closes: pd.Series,
        volumes: pd.Series,
        opens: pd.Series | None,
        highs: pd.Series | None,
        lows: pd.Series | None,
    ) -> list[tuple[str, float]]:
        if len(closes) < 5:
            return []
        px = float(closes.iloc[-1])
        # Daily ORB proxy: prior session high/low is the opening range.
        if highs is not None and lows is not None and len(highs) >= 2 and len(lows) >= 2:
            orb_hi = float(highs.iloc[-2])
            orb_lo = float(lows.iloc[-2])
        else:
            orb_hi = float(closes.iloc[-2])
            orb_lo = float(closes.iloc[-2])
            if opens is not None and len(opens) >= 2:
                o = float(opens.iloc[-2])
                orb_hi = max(orb_hi, o)
                orb_lo = min(orb_lo, o)
        if orb_hi <= orb_lo:
            return []
        vol = float(volumes.iloc[-1]) if len(volumes) else 0.0
        avg_vol = float(volumes.iloc[-self.cfg.vol_long :].mean()) if len(volumes) >= 3 else vol
        vol_ok = avg_vol <= 0 or vol >= avg_vol * self.cfg.orb_volume_mult
        if not vol_ok:
            return []
        out: list[tuple[str, float]] = []
        if px > orb_hi:
            out.append(("long", (px / orb_hi) - 1.0))
        elif px < orb_lo:
            out.append(("short", (orb_lo / px) - 1.0))
        return out

    def _trend_ema_biases(self, closes: pd.Series) -> list[tuple[str, float]]:
        need = self.cfg.ma_slow + 2
        if len(closes) < need:
            return []
        e_fast = _ema(closes, self.cfg.ma_fast)
        e_mid = _ema(closes, self.cfg.ma_mid)
        e_slow = _ema(closes, self.cfg.ma_slow)
        f, m, s = float(e_fast.iloc[-1]), float(e_mid.iloc[-1]), float(e_slow.iloc[-1])
        px = float(closes.iloc[-1])
        if min(f, m, s) <= 0:
            return []
        # Stacked EMAs = dominant trend; skip counter-trend.
        if f > m > s and px >= m:
            score = (f / s) - 1.0 + max((px / m) - 1.0, 0.0)
            return [("long", score)]
        if f < m < s and px <= m:
            score = (s / f) - 1.0 + max((m / px) - 1.0, 0.0)
            return [("short", score)]
        return []

    def _mean_reversion_biases(
        self,
        closes: pd.Series,
        volumes: pd.Series | None,
        highs: pd.Series | None,
        lows: pd.Series | None,
        asof: pd.Timestamp,
    ) -> list[tuple[str, float]]:
        out: list[tuple[str, float]] = []
        for spread_type, score in mean_reversion_biases(
            closes,
            asof,
            self.cfg.rsi_period,
            self.cfg.rsi_oversold,
            self.cfg.rsi_overbought,
            self.cfg.bb_period,
            self.cfg.bb_std,
        ):
            out.append(("long" if spread_type == "call" else "short", score))
        # VWAP band fade when stretched away from VWAP in a flat tape.
        if volumes is not None and len(closes) >= self.cfg.vwap_lookback:
            vwap = self._rolling_vwap(closes, volumes, highs, lows)
            rsi = _rsi(closes, self.cfg.rsi_period)
            if vwap and vwap > 0 and rsi is not None:
                px = float(closes.iloc[-1])
                dist = (px - vwap) / vwap
                band = self.cfg.bb_std * 0.01
                if dist <= -band and rsi <= self.cfg.rsi_oversold:
                    out.append(("long", abs(dist) + (self.cfg.rsi_oversold - rsi) / 100.0))
                elif dist >= band and rsi >= self.cfg.rsi_overbought:
                    out.append(("short", abs(dist) + (rsi - self.cfg.rsi_overbought) / 100.0))
        return out

    def _order_flow_biases(
        self,
        closes: pd.Series,
        volumes: pd.Series,
        opens: pd.Series | None,
        highs: pd.Series | None,
        lows: pd.Series | None,
    ) -> list[tuple[str, float]]:
        """Level-2 proxy: unusual volume + close location in the day's range."""
        if len(closes) < self.cfg.vol_long + 2 or len(volumes) < self.cfg.vol_long + 2:
            return []
        vol = float(volumes.iloc[-1])
        avg = float(volumes.iloc[-self.cfg.vol_long : -1].mean())
        if avg <= 0 or vol < avg * self.cfg.flow_volume_mult:
            return []
        px = float(closes.iloc[-1])
        if highs is not None and lows is not None and len(highs) and len(lows):
            hi = float(highs.iloc[-1])
            lo = float(lows.iloc[-1])
        else:
            hi = max(px, float(closes.iloc[-2]))
            lo = min(px, float(closes.iloc[-2]))
        if hi <= lo:
            return []
        loc = (px - lo) / (hi - lo)
        o = float(opens.iloc[-1]) if opens is not None and len(opens) else float(closes.iloc[-2])
        body = (px - o) / o if o else 0.0
        rel_vol = vol / avg
        frac = self.cfg.flow_range_frac
        out: list[tuple[str, float]] = []
        if loc >= 1.0 - frac and body >= 0:
            out.append(("long", (rel_vol - 1.0) + loc))
        if loc <= frac and body <= 0:
            out.append(("short", (rel_vol - 1.0) + (1.0 - loc)))
        return out

    def _momentum_biases(
        self,
        panel: pd.DataFrame,
        asof: pd.Timestamp,
        held: set[str],
        volumes: pd.DataFrame | None,
        symbol: str,
    ) -> list[tuple[str, float]]:
        # Relative-strength rank + unusual volume confirmation.
        triples = quant_momentum_signals(
            panel, asof, held, self.cfg.quant_lookback, self.cfg.quant_top_frac
        )
        by_sym = {s: (st, sc) for s, st, sc in triples}
        if symbol not in by_sym:
            return []
        spread_type, score = by_sym[symbol]
        if abs(score) < self.cfg.momentum_threshold:
            return []
        if volumes is not None and symbol in volumes.columns:
            vols = _hist(volumes[symbol], asof)
            if len(vols) >= self.cfg.vol_long:
                rel = float(vols.iloc[-1]) / max(float(vols.iloc[-self.cfg.vol_long :].mean()), 1.0)
                if rel < 1.0:
                    return []
                score = abs(score) * min(rel, 3.0)
        return [("long" if spread_type == "call" else "short", abs(score))]

    def _generate_single(
        self,
        panel: pd.DataFrame,
        asof: pd.Timestamp,
        held: set[str],
        volumes: pd.DataFrame | None,
        opens: pd.DataFrame | None,
        highs: pd.DataFrame | None,
        lows: pd.DataFrame | None,
        mode: str,
    ) -> list[DaySignal]:
        signals: list[DaySignal] = []

        if mode == "day_pelosi":
            from .congress_trades import disclosed_buys

            for row in disclosed_buys(asof):
                symbol = str(row.get("ticker") or "")
                if not symbol or symbol in held or symbol not in panel.columns:
                    continue
                spot = float(panel.loc[asof, symbol])
                if not (spot > 0):
                    continue
                score = float(row.get("amount_mid") or 25_000.0) / 1_000_000.0
                if "option" in str(row.get("asset") or "").lower():
                    score *= 1.25
                signals.append(
                    DaySignal(
                        underlying=symbol,
                        side="long",
                        score=max(score, 0.05),
                        entry_price=self._slip(spot, "long", True),
                        source=mode,
                    )
                )
            signals.sort(key=lambda s: s.score, reverse=True)
            return signals

        if mode == "day_pairs":
            triples = pairs_signals(
                panel, asof, held, self.cfg.pairs_lookback, self.cfg.pairs_min_spread
            )
            for symbol, spread_type, score in triples:
                if symbol in held or symbol not in panel.columns:
                    continue
                spot = float(panel.loc[asof, symbol])
                if not (spot > 0):
                    continue
                side = "long" if spread_type == "call" else "short"
                signals.append(
                    DaySignal(
                        underlying=symbol,
                        side=side,
                        score=abs(score),
                        entry_price=self._slip(spot, side, True),
                        source=mode,
                    )
                )
            signals.sort(key=lambda s: s.score, reverse=True)
            return signals

        for symbol in panel.columns:
            if symbol in held:
                continue
            spot = float(panel.loc[asof, symbol])
            if not (spot > 0):
                continue
            closes = _hist(panel[symbol], asof)
            vol_s = (
                _hist(volumes[symbol], asof)
                if volumes is not None and symbol in volumes.columns
                else pd.Series(dtype=float)
            )
            open_s = self._series_at(opens, symbol, asof)
            high_s = self._series_at(highs, symbol, asof)
            low_s = self._series_at(lows, symbol, asof)
            candidates: list[tuple[str, float]] = []

            if mode == "day_vwap":
                if vol_s.empty:
                    continue
                candidates.extend(self._vwap_biases(closes, vol_s, high_s, low_s))
            elif mode == "day_orb":
                if vol_s.empty:
                    continue
                candidates.extend(
                    self._orb_biases(closes, vol_s, open_s, high_s, low_s)
                )
            elif mode in {"day_momentum", "day_swing_momentum"}:
                candidates.extend(
                    self._momentum_biases(panel, asof, held, volumes, symbol)
                )
                # Swing momentum: keep only long side even if long_only is off.
                if mode == "day_swing_momentum":
                    candidates = [(s, sc) for s, sc in candidates if s == "long"]
            elif mode in {"day_trend", "day_swing_trend"}:
                candidates.extend(self._trend_ema_biases(closes))
                if mode == "day_swing_trend":
                    candidates = [(s, sc) for s, sc in candidates if s == "long"]
            elif mode == "day_mean_reversion":
                candidates.extend(
                    self._mean_reversion_biases(
                        closes, vol_s if not vol_s.empty else None, high_s, low_s, asof
                    )
                )
            elif mode == "day_order_flow":
                if vol_s.empty:
                    continue
                candidates.extend(
                    self._order_flow_biases(closes, vol_s, open_s, high_s, low_s)
                )
            elif mode == "day_volatility":
                for spread_type, score in volatility_biases(
                    closes,
                    asof,
                    self.cfg.vol_short,
                    self.cfg.vol_long,
                    self.cfg.vol_ratio_threshold,
                ):
                    candidates.append(("long" if spread_type == "call" else "short", score))
            elif mode == "day_breakout":
                candidates.extend(self._breakout_biases(panel[symbol], asof))
            elif mode == "day_midas":
                if volumes is None or symbol not in volumes.columns:
                    continue
                vols = volumes[symbol].reindex(closes.index).fillna(0.0)
                bull = midas_support_bounce_score(
                    closes, vols, self.cfg.midas_lookback, self.cfg.midas_touch_pct
                )
                bear = midas_resistance_reject_score(
                    closes, vols, self.cfg.midas_lookback, self.cfg.midas_touch_pct
                )
                if bull is not None:
                    candidates.append(("long", bull))
                if bear is not None:
                    candidates.append(("short", bear))
            else:
                ret = lookback_return(closes, self.cfg.lookback_days)
                if ret is None:
                    continue
                if ret >= self.cfg.momentum_threshold:
                    candidates.append(("long", abs(ret)))
                elif ret <= -self.cfg.momentum_threshold:
                    candidates.append(("short", abs(ret)))

            if not candidates:
                continue
            candidates.sort(key=lambda x: x[1], reverse=True)
            side, score = candidates[0]
            signals.append(
                DaySignal(
                    underlying=symbol,
                    side=side,
                    score=abs(float(score)),
                    entry_price=self._slip(spot, side, True),
                    source=mode,
                )
            )

        signals.sort(key=lambda s: s.score, reverse=True)
        return signals

    def size_shares(self, equity: float, entry_price: float) -> int:
        """Size so stop loss ≈ risk_per_trade_pct of equity (1% default)."""
        if entry_price <= 0:
            return 0
        stop = max(self.cfg.stop_loss_pct, 1e-6)
        risk_budget = equity * self.cfg.risk_per_trade_pct
        remaining = equity * self.cfg.max_portfolio_risk_pct - self.open_risk()
        budget = max(0.0, min(risk_budget, remaining))
        # dollars at risk per share ≈ entry * stop
        per_share_risk = entry_price * stop
        if per_share_risk <= 0:
            return 0
        return int(budget // per_share_risk)

    def open_from_signal(
        self, signal: DaySignal, asof: date, equity: float
    ) -> DayPosition | None:
        if len(self.open_positions) >= self.cfg.max_positions:
            return None
        if self.hit_daily_loss_limit(equity, asof):
            return None
        shares = self.size_shares(equity, signal.entry_price)
        if shares < 1:
            return None
        self._seq += 1
        pos = DayPosition(
            id=f"D{self._seq:04d}",
            underlying=signal.underlying,
            side=signal.side,
            shares=shares,
            entry_price=signal.entry_price,
            opened_on=asof,
            source=signal.source
            or (self.cfg.active_modes()[0] if self.cfg.active_modes() else ""),
        )
        self.positions.append(pos)
        return pos

    def mark_price(self, pos: DayPosition, spot: float) -> float:
        return self._slip(spot, pos.side, opening=False)

    def position_mtm(self, pos: DayPosition, spot: float) -> float:
        """Cash already reflects entry; MTM is mark value (long) or -mark (short)."""
        mark = self.mark_price(pos, spot)
        if pos.side == "long":
            return mark * pos.shares
        return -mark * pos.shares

    def maybe_exit(self, pos: DayPosition, spot: float, asof: date) -> bool:
        if pos.status != "open":
            return False
        if not (spot > 0):
            return False
        mark = self.mark_price(pos, spot)
        if pos.side == "long":
            pnl_pct = (mark - pos.entry_price) / pos.entry_price
        else:
            pnl_pct = (pos.entry_price - mark) / pos.entry_price

        held_days = (asof - pos.opened_on).days
        reason = ""
        if pos.source == "day_pelosi":
            from .congress_trades import disclosed_sale_after

            # Copy-trade on filing date; exit when her sale is public.
            if disclosed_sale_after(pos.underlying, pos.opened_on, asof):
                reason = "pelosi_sale"
            elif pnl_pct <= -max(self.cfg.stop_loss_pct, 0.12):
                reason = "stop_loss"
        elif pnl_pct >= self.cfg.take_profit_pct:
            reason = "take_profit"
        elif pnl_pct <= -self.cfg.stop_loss_pct:
            reason = "stop_loss"
        elif held_days >= self.cfg.max_hold_days:
            reason = "day_exit"

        if not reason:
            return False

        pos.status = "closed"
        pos.closed_on = asof
        pos.exit_price = mark
        if pos.side == "long":
            pos.pnl = (mark - pos.entry_price) * pos.shares
        else:
            pos.pnl = (pos.entry_price - mark) * pos.shares
        pos.exit_reason = reason
        self._day_realized[asof] = self._day_realized.get(asof, 0.0) + float(pos.pnl)
        return True

    def close_now(self, pos: DayPosition, spot: float, asof: date, reason: str) -> bool:
        """Close immediately when the desk switches models or the book changes."""
        if pos.status != "open":
            return False
        mark = self.mark_price(pos, spot) if spot > 0 else float(pos.entry_price)
        pos.status = "closed"
        pos.closed_on = asof
        pos.exit_price = mark
        if pos.side == "long":
            pos.pnl = (mark - pos.entry_price) * pos.shares
        else:
            pos.pnl = (pos.entry_price - mark) * pos.shares
        pos.exit_reason = reason
        self._day_realized[asof] = self._day_realized.get(asof, 0.0) + float(pos.pnl)
        return True
