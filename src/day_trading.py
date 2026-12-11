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
    trend_biases,
    volatility_biases,
    _hist,
)

DAY_STRATEGY_CHOICES = (
    ("day_momentum", "Day momentum (1–5d)"),
    ("day_mean_reversion", "Day mean reversion (RSI)"),
    ("day_trend", "Day trend (fast MA)"),
    ("day_breakout", "Day breakout"),
    ("day_volatility", "Day volatility burst"),
    ("day_pairs", "Day relative strength"),
    ("day_midas", "Day MIDAS bounce/reject"),
)

DAY_STRATEGY_IDS = frozenset(k for k, _ in DAY_STRATEGY_CHOICES)

DEFAULT_DAY_ENSEMBLE: tuple[str, ...] = (
    "day_momentum",
    "day_mean_reversion",
    "day_trend",
    "day_breakout",
    "day_volatility",
    "day_pairs",
    "day_midas",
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
    ma_fast: int = 10
    ma_slow: int = 30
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
    quant_lookback: int = 10
    quant_top_frac: float = 0.3
    breakout_lookback: int = 10
    max_positions: int = 4
    risk_per_trade_pct: float = 0.05
    max_portfolio_risk_pct: float = 0.25
    take_profit_pct: float = 0.02
    stop_loss_pct: float = 0.015
    max_hold_days: int = 1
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
        return max(self.ma_slow, self.breakout_lookback, self.quant_lookback, self.vol_long, 40) + 5


class DayTrader:
    def __init__(self, cfg: DayConfig):
        self.cfg = cfg
        self.positions: list[DayPosition] = []
        self._seq = 0

    @property
    def open_positions(self) -> list[DayPosition]:
        return [p for p in self.positions if p.status == "open"]

    def open_risk(self) -> float:
        return sum(abs(p.entry_price * p.shares) for p in self.open_positions)

    def _slip(self, price: float, side: str, opening: bool) -> float:
        # Buy higher / sell lower vs mid.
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
    ) -> list[DaySignal]:
        modes = self.cfg.active_modes()
        if len(modes) > 1:
            return self._generate_ensemble(panel, asof, held, volumes, modes)
        mode = modes[0] if modes else "day_momentum"
        return self._generate_single(panel, asof, held, volumes, mode)

    def _generate_ensemble(
        self,
        panel: pd.DataFrame,
        asof: pd.Timestamp,
        held: set[str],
        volumes: pd.DataFrame | None,
        modes: list[str],
    ) -> list[DaySignal]:
        best: dict[str, DaySignal] = {}
        prior_name, prior_modes = self.cfg.name, list(self.cfg.ensemble_modes)
        try:
            for mode in modes:
                self.cfg.name = mode
                self.cfg.ensemble_modes = []
                for sig in self._generate_single(panel, asof, held, volumes, mode):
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

    def _generate_single(
        self,
        panel: pd.DataFrame,
        asof: pd.Timestamp,
        held: set[str],
        volumes: pd.DataFrame | None,
        mode: str,
    ) -> list[DaySignal]:
        signals: list[DaySignal] = []

        if mode == "day_pairs":
            triples = pairs_signals(
                panel, asof, held, self.cfg.pairs_lookback, self.cfg.pairs_min_spread
            )
            for symbol, spread_type, score in triples:
                if symbol in held or symbol not in panel.columns:
                    continue
                spot = float(panel.loc[asof, symbol])
                if spot <= 0:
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

        if mode == "day_momentum":
            triples = quant_momentum_signals(
                panel, asof, held, self.cfg.quant_lookback, self.cfg.quant_top_frac
            )
            # Also keep a short lookback threshold filter via score magnitude.
            for symbol, spread_type, score in triples:
                if symbol not in panel.columns or abs(score) < self.cfg.momentum_threshold:
                    continue
                spot = float(panel.loc[asof, symbol])
                if spot <= 0:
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
            if spot <= 0:
                continue
            closes = panel[symbol]
            candidates: list[tuple[str, float]] = []

            if mode == "day_mean_reversion":
                for spread_type, score in mean_reversion_biases(
                    closes,
                    asof,
                    self.cfg.rsi_period,
                    self.cfg.rsi_oversold,
                    self.cfg.rsi_overbought,
                    self.cfg.bb_period,
                    self.cfg.bb_std,
                ):
                    candidates.append(("long" if spread_type == "call" else "short", score))
            elif mode == "day_trend":
                for spread_type, score in trend_biases(
                    closes, asof, self.cfg.ma_fast, self.cfg.ma_slow
                ):
                    candidates.append(("long" if spread_type == "call" else "short", score))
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
                candidates.extend(self._breakout_biases(closes, asof))
            elif mode == "day_midas":
                if volumes is None or symbol not in volumes.columns:
                    continue
                hist = _hist(closes, asof)
                vols = volumes[symbol].reindex(hist.index).fillna(0.0)
                bull = midas_support_bounce_score(
                    hist, vols, self.cfg.midas_lookback, self.cfg.midas_touch_pct
                )
                bear = midas_resistance_reject_score(
                    hist, vols, self.cfg.midas_lookback, self.cfg.midas_touch_pct
                )
                if bull is not None:
                    candidates.append(("long", bull))
                if bear is not None:
                    candidates.append(("short", bear))
            else:
                # day_momentum fallback: short lookback return.
                ret = lookback_return(_hist(closes, asof), self.cfg.lookback_days)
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
                    score=abs(score),
                    entry_price=self._slip(spot, side, True),
                    source=mode,
                )
            )

        signals.sort(key=lambda s: s.score, reverse=True)
        return signals

    def size_shares(self, equity: float, entry_price: float) -> int:
        if entry_price <= 0:
            return 0
        risk_budget = equity * self.cfg.risk_per_trade_pct
        remaining = equity * self.cfg.max_portfolio_risk_pct - self.open_risk()
        budget = max(0.0, min(risk_budget, remaining))
        return int(budget // entry_price)

    def open_from_signal(self, signal: DaySignal, asof: date, equity: float) -> DayPosition | None:
        if len(self.open_positions) >= self.cfg.max_positions:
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
            source=signal.source or (self.cfg.active_modes()[0] if self.cfg.active_modes() else ""),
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
        mark = self.mark_price(pos, spot)
        if pos.side == "long":
            pnl_pct = (mark - pos.entry_price) / pos.entry_price
        else:
            pnl_pct = (pos.entry_price - mark) / pos.entry_price

        held_days = (asof - pos.opened_on).days
        reason = ""
        if pnl_pct >= self.cfg.take_profit_pct:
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
        return True
