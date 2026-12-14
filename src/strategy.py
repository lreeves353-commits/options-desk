"""Defined-risk debit and credit spreads (calls and puts)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

import pandas as pd

from .midas import midas_resistance_reject_score, midas_support_bounce_score
from .options_metrics import current_iv_proxy
from .options_pricing import make_quote, strike_for_delta
from .signals import (
    bear_market_signals,
    iv_premium_signals,
    mean_reversion_biases,
    pairs_signals,
    probability_signals,
    quant_momentum_signals,
    quant_scan_signals,
    trend_biases,
    volatility_biases,
)

STRATEGY_CHOICES = (
    ("pelosi", "Nancy Pelosi copy (House Clerk call spreads)"),
    ("midas_aggressive", "MIDAS levered — 2× size / same signals"),
    ("midas", "MIDAS call + put spreads (+31%)"),
    ("bear_market", "Bear market model (+2%)"),
    ("mean_reversion", "Mean reversion (RSI + Bollinger)"),
    ("momentum", "Momentum call + put spreads"),
    ("trend", "Trend following (50/200 MA)"),
    ("pairs", "Market neutral / pairs"),
    ("volatility", "Volatility expansion"),
    ("quant_momentum", "Quantitative momentum"),
    ("iv_premium", "IV Rank premium selling"),
    ("probability", "Probability / delta selling"),
    ("quant_scan", "Quant scan (trend + IV Rank)"),
)

STRATEGY_IDS = frozenset(k for k, _ in STRATEGY_CHOICES)

# High-conviction MIDAS: shorter DTE, higher delta, larger risk budget.
AGGRESSIVE_MODES = frozenset({"midas_aggressive"})

# Proven on 2026-01-01..2026-12-01 theme book (~+33% ensemble).
DEFAULT_ENSEMBLE: tuple[str, ...] = (
    "midas",
    "bear_market",
    "mean_reversion",
)

_MODEL_MODES = frozenset({"iv_premium", "probability", "bear_market", "quant_scan"})
_CROSS_MODES = frozenset({"pairs", "quant_momentum"}) | _MODEL_MODES


def normalize_modes(modes: list[str] | tuple[str, ...] | None) -> list[str]:
    """Dedupe and keep only known strategy ids (order preserved)."""
    if not modes:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for raw in modes:
        name = str(raw).strip().lower()
        if name == "ensemble":
            continue
        if name not in STRATEGY_IDS or name in seen:
            continue
        seen.add(name)
        out.append(name)
    return out


@dataclass
class SpreadLeg:
    right: str
    strike: float
    side: str  # "buy" or "sell"
    entry_price: float
    dte_at_entry: int


@dataclass
class Position:
    id: str
    underlying: str
    opened_on: date
    # Kept as long_call/short_call for JSON compat; rights may be C or P.
    long_call: SpreadLeg
    short_call: SpreadLeg
    contracts: int
    debit_paid: float  # debit paid OR credit received (see structure)
    max_risk: float
    spread_type: str = "call"  # call | put
    structure: str = "debit"  # debit | credit
    source: str = ""  # originating model when running ensemble
    status: str = "open"
    closed_on: date | None = None
    exit_credit: float | None = None  # close proceeds (debit) or close cost (credit)
    pnl: float = 0.0
    exit_reason: str = ""


@dataclass
class Signal:
    underlying: str
    momentum: float  # ranking score (always positive magnitude)
    long_strike: float
    short_strike: float
    dte: int
    debit_ask: float  # net debit OR net credit depending on structure
    long_ask: float
    short_bid: float
    spread_type: str = "call"  # call | put
    structure: str = "debit"  # debit | credit
    width: float = 0.0
    pop: float | None = None
    iv_used: float | None = None
    source: str = ""  # originating model id


@dataclass
class StrategyConfig:
    name: str = "momentum"
    # When non-empty (or name == "ensemble"), run these models together.
    ensemble_modes: list[str] = field(default_factory=list)
    lookback_days: int = 20
    momentum_threshold: float = 0.03
    midas_lookback: int = 60
    midas_touch_pct: float = 0.015
    ma_fast: int = 50
    ma_slow: int = 200
    rsi_period: int = 14
    rsi_oversold: float = 30.0
    rsi_overbought: float = 70.0
    bb_period: int = 20
    bb_std: float = 2.0
    pairs_lookback: int = 20
    pairs_min_spread: float = 0.05
    vol_short: int = 10
    vol_long: int = 60
    vol_ratio_threshold: float = 1.4
    quant_lookback: int = 60
    quant_top_frac: float = 0.3
    iv_rank_min: float = 50.0
    sell_delta: float = 0.20
    wing_delta: float = 0.10
    dte_target: int = 45
    long_delta: float = 0.55
    short_delta: float = 0.30
    max_positions: int = 4
    risk_per_trade_pct: float = 0.05
    max_portfolio_risk_pct: float = 0.20
    take_profit_pct: float = 0.50
    stop_loss_pct: float = 0.50
    min_dte_to_hold: int = 7
    iv_annual: float = 0.28
    bid_ask_spread_pct: float = 0.04
    risk_free_rate: float = 0.045
    use_dynamic_iv: bool = True

    def active_modes(self) -> list[str]:
        modes = normalize_modes(self.ensemble_modes)
        if modes:
            return modes
        name = (self.name or "momentum").lower()
        if name == "ensemble":
            return list(DEFAULT_ENSEMBLE)
        if name in STRATEGY_IDS:
            return [name]
        return ["momentum"]

    def min_history_bars(self) -> int:
        modes = self.active_modes()
        return max(self._min_bars_for(m) for m in modes)

    def _min_bars_for(self, mode: str) -> int:
        if mode in {"trend", "bear_market", "quant_scan"}:
            return self.ma_slow + 5
        if mode == "mean_reversion":
            return max(self.rsi_period, self.bb_period) + 5
        if mode == "pairs":
            return self.pairs_lookback + 5
        if mode == "volatility":
            return self.vol_long + 10
        if mode == "quant_momentum":
            return self.quant_lookback + 5
        if mode in {"iv_premium", "probability"}:
            return 260
        if mode in {"midas", "midas_aggressive"}:
            return self.midas_lookback + 5
        if mode == "pelosi":
            return 40
        return self.lookback_days + 5

    def is_aggressive(self) -> bool:
        modes = self.active_modes()
        return bool(modes) and all(m in AGGRESSIVE_MODES for m in modes)


class MomentumBullCallSpread:
    def __init__(self, cfg: StrategyConfig):
        self.cfg = cfg
        self.positions: list[Position] = []
        self._seq = 0

    @property
    def open_positions(self) -> list[Position]:
        return [p for p in self.positions if p.status == "open"]

    def open_risk(self) -> float:
        return sum(p.max_risk for p in self.open_positions)

    def _sigma_for(self, closes: pd.Series | None, asof: pd.Timestamp | None = None) -> float:
        if self.cfg.use_dynamic_iv and closes is not None:
            # Prefer already-truncated history when callers pass a view.
            if asof is not None and len(closes) and closes.index[-1] != asof:
                hist = closes.loc[:asof]
            else:
                hist = closes
            iv = current_iv_proxy(hist, 20)
            if iv is not None:
                return max(iv, 0.08)
        return self.cfg.iv_annual

    def momentum(self, closes: pd.Series, asof: pd.Timestamp) -> float | None:
        hist = closes.loc[:asof].dropna()
        if len(hist) <= self.cfg.lookback_days:
            return None
        past = hist.iloc[-(self.cfg.lookback_days + 1)]
        now = hist.iloc[-1]
        if past <= 0:
            return None
        return float(now / past - 1.0)

    def _biases(
        self,
        symbol: str,
        panel: pd.DataFrame,
        asof: pd.Timestamp,
        volumes: pd.DataFrame | None,
    ) -> list[tuple[str, float]]:
        """Return list of (spread_type, score) candidates for a symbol."""
        mode = (self.cfg.name or "momentum").lower()
        out: list[tuple[str, float]] = []
        closes = panel[symbol]

        if mode in {"midas", "midas_aggressive"}:
            if volumes is None or symbol not in volumes.columns:
                return out
            hist = closes.loc[:asof].dropna()
            vols = volumes[symbol].reindex(hist.index).fillna(0.0)
            # Levered MIDAS keeps the same S/R touch band as the +31% book.
            # Extra aggression comes from sizing, not noisier entries.
            touch = self.cfg.midas_touch_pct
            bull = midas_support_bounce_score(
                hist, vols, self.cfg.midas_lookback, touch
            )
            bear = midas_resistance_reject_score(
                hist, vols, self.cfg.midas_lookback, touch
            )
            if bull is not None:
                out.append(("call", bull))
            if bear is not None:
                out.append(("put", bear))
            return out

        if mode == "trend":
            return trend_biases(closes, asof, self.cfg.ma_fast, self.cfg.ma_slow)

        if mode == "mean_reversion":
            return mean_reversion_biases(
                closes,
                asof,
                self.cfg.rsi_period,
                self.cfg.rsi_oversold,
                self.cfg.rsi_overbought,
                self.cfg.bb_period,
                self.cfg.bb_std,
            )

        if mode == "volatility":
            return volatility_biases(
                closes,
                asof,
                self.cfg.vol_short,
                self.cfg.vol_long,
                self.cfg.vol_ratio_threshold,
            )

        mom = self.momentum(closes, asof)
        if mom is None:
            return out
        if mom >= self.cfg.momentum_threshold:
            out.append(("call", mom))
        if mom <= -self.cfg.momentum_threshold:
            out.append(("put", abs(mom)))
        return out

    def _debit_structure_params(self) -> tuple[float, float, int]:
        """Return (long_delta, short_delta, dte) for the active mode."""
        # Levered MIDAS uses the same defined-risk structure as baseline MIDAS;
        # aggression is applied in risk budgets / position counts only.
        dte = self.cfg.dte_target
        if (self.cfg.name or "").lower() == "pelosi":
            dte = max(dte, 60)
        return self.cfg.long_delta, self.cfg.short_delta, dte

    def _build_debit_spread(
        self,
        symbol: str,
        spot: float,
        spread_type: str,
        score: float,
        sigma: float | None = None,
    ) -> Signal | None:
        right = "C" if spread_type == "call" else "P"
        step = 1.0 if spot >= 50 else 0.5
        iv = sigma if sigma is not None else self.cfg.iv_annual
        long_delta, short_delta, dte = self._debit_structure_params()
        long_k = strike_for_delta(
            spot, long_delta, dte, self.cfg.risk_free_rate, iv, right, step
        )
        short_k = strike_for_delta(
            spot, short_delta, dte, self.cfg.risk_free_rate, iv, right, step
        )
        if right == "C":
            if short_k <= long_k:
                short_k = long_k + step
        else:
            if long_k <= short_k:
                long_k = short_k + step

        long_q = make_quote(
            symbol, spot, long_k, dte, self.cfg.risk_free_rate, iv, right, self.cfg.bid_ask_spread_pct
        )
        short_q = make_quote(
            symbol, spot, short_k, dte, self.cfg.risk_free_rate, iv, right, self.cfg.bid_ask_spread_pct
        )
        debit = long_q.ask - short_q.bid
        width = abs(short_k - long_k)
        if debit <= 0.05 or debit >= width:
            return None
        return Signal(
            underlying=symbol,
            momentum=score,
            long_strike=long_k,
            short_strike=short_k,
            dte=dte,
            debit_ask=debit,
            long_ask=long_q.ask,
            short_bid=short_q.bid,
            spread_type=spread_type,
            structure="debit",
            width=width,
            iv_used=iv,
        )

    def _build_credit_spread(
        self,
        symbol: str,
        spot: float,
        spread_type: str,
        score: float,
        sigma: float | None = None,
    ) -> Signal | None:
        """Sell ~sell_delta, buy ~wing_delta further OTM (defined-risk credit)."""
        right = "C" if spread_type == "call" else "P"
        step = 1.0 if spot >= 50 else 0.5
        iv = sigma if sigma is not None else self.cfg.iv_annual
        short_k = strike_for_delta(
            spot, self.cfg.sell_delta, self.cfg.dte_target, self.cfg.risk_free_rate, iv, right, step
        )
        long_k = strike_for_delta(
            spot, self.cfg.wing_delta, self.cfg.dte_target, self.cfg.risk_free_rate, iv, right, step
        )
        if right == "C":
            # Call credit: short lower, long higher
            if long_k <= short_k:
                long_k = short_k + step
        else:
            # Put credit: short higher, long lower
            if short_k <= long_k:
                short_k = long_k + step

        short_q = make_quote(
            symbol, spot, short_k, self.cfg.dte_target, self.cfg.risk_free_rate, iv, right, self.cfg.bid_ask_spread_pct
        )
        long_q = make_quote(
            symbol, spot, long_k, self.cfg.dte_target, self.cfg.risk_free_rate, iv, right, self.cfg.bid_ask_spread_pct
        )
        credit = short_q.bid - long_q.ask
        width = abs(short_k - long_k)
        if credit <= 0.05 or credit >= width:
            return None
        from .options_pricing import probability_otm

        pop = probability_otm(spot, short_k, self.cfg.dte_target, self.cfg.risk_free_rate, iv, right)
        return Signal(
            underlying=symbol,
            momentum=score,
            long_strike=long_k,
            short_strike=short_k,
            dte=self.cfg.dte_target,
            debit_ask=credit,  # stores credit received
            long_ask=long_q.ask,
            short_bid=short_q.bid,
            spread_type=spread_type,
            structure="credit",
            width=width,
            pop=pop,
            iv_used=iv,
        )

    def _build_spread(
        self,
        symbol: str,
        spot: float,
        spread_type: str,
        structure: str,
        score: float,
        sigma: float | None = None,
    ) -> Signal | None:
        if structure == "credit":
            return self._build_credit_spread(symbol, spot, spread_type, score, sigma)
        return self._build_debit_spread(symbol, spot, spread_type, score, sigma)

    def generate_signals(
        self,
        panel: pd.DataFrame,
        asof: pd.Timestamp,
        held: set[str],
        volumes: pd.DataFrame | None = None,
    ) -> list[Signal]:
        modes = self.cfg.active_modes()
        if len(modes) > 1:
            return self._generate_ensemble(panel, asof, held, volumes, modes)

        mode = modes[0] if modes else "momentum"
        # Isolate name for this pass without mutating shared config permanently.
        prior_name, prior_modes = self.cfg.name, list(self.cfg.ensemble_modes)
        self.cfg.name = mode
        self.cfg.ensemble_modes = []
        try:
            return self._generate_single(panel, asof, held, volumes, mode)
        finally:
            self.cfg.name = prior_name
            self.cfg.ensemble_modes = prior_modes

    def _generate_single(
        self,
        panel: pd.DataFrame,
        asof: pd.Timestamp,
        held: set[str],
        volumes: pd.DataFrame | None,
        mode: str,
    ) -> list[Signal]:
        signals: list[Signal] = []

        if mode == "pelosi":
            return self._pelosi_signals(panel, asof, held)

        if mode in _CROSS_MODES:
            if mode == "pairs":
                triples = [
                    (s, t, "debit", sc)
                    for s, t, sc in pairs_signals(
                        panel, asof, held, self.cfg.pairs_lookback, self.cfg.pairs_min_spread
                    )
                ]
            elif mode == "quant_momentum":
                triples = [
                    (s, t, "debit", sc)
                    for s, t, sc in quant_momentum_signals(
                        panel, asof, held, self.cfg.quant_lookback, self.cfg.quant_top_frac
                    )
                ]
            elif mode == "iv_premium":
                triples = iv_premium_signals(panel, asof, held, self.cfg.iv_rank_min)
            elif mode == "probability":
                triples = probability_signals(panel, asof, held, ivr_min=30.0)
            elif mode == "bear_market":
                triples = bear_market_signals(panel, asof, held, self.cfg.lookback_days)
            else:
                triples = quant_scan_signals(panel, asof, held, self.cfg.lookback_days)

            triples.sort(key=lambda x: x[3], reverse=True)
            seen: set[str] = set()
            for symbol, spread_type, structure, score in triples:
                if symbol in held or symbol in seen or symbol not in panel.columns:
                    continue
                spot = float(panel.loc[asof, symbol])
                if not (spot > 0):
                    continue
                sigma = self._sigma_for(panel[symbol], asof)
                sig = self._build_spread(symbol, spot, spread_type, structure, score, sigma)
                if sig is not None:
                    sig.source = mode
                    signals.append(sig)
                    seen.add(symbol)
            signals.sort(key=lambda s: s.momentum, reverse=True)
            return signals

        for symbol in panel.columns:
            if symbol in held:
                continue
            spot = float(panel.loc[asof, symbol])
            if not (spot > 0):
                continue
            sigma = self._sigma_for(panel[symbol], asof)
            candidates = self._biases(symbol, panel, asof, volumes)
            candidates.sort(key=lambda x: x[1], reverse=True)
            for spread_type, score in candidates:
                sig = self._build_debit_spread(symbol, spot, spread_type, score, sigma)
                if sig is not None:
                    sig.source = mode
                    signals.append(sig)
                    break

        signals.sort(key=lambda s: s.momentum, reverse=True)
        return signals

    def _pelosi_signals(
        self,
        panel: pd.DataFrame,
        asof: pd.Timestamp,
        held: set[str],
    ) -> list[Signal]:
        from .congress_trades import disclosed_buys

        signals: list[Signal] = []
        for row in disclosed_buys(asof):
            symbol = str(row.get("ticker") or "")
            if not symbol or symbol in held or symbol not in panel.columns:
                continue
            spot = float(panel.loc[asof, symbol])
            if not (spot > 0):
                continue
            sigma = self._sigma_for(panel[symbol], asof)
            score = float(row.get("amount_mid") or 25_000.0) / 1_000_000.0
            if "option" in str(row.get("asset") or "").lower():
                score *= 1.25
            sig = self._build_debit_spread(symbol, spot, "call", max(score, 0.05), sigma)
            if sig is None:
                continue
            sig.source = "pelosi"
            signals.append(sig)
        signals.sort(key=lambda s: s.momentum, reverse=True)
        return signals

    def _generate_ensemble(
        self,
        panel: pd.DataFrame,
        asof: pd.Timestamp,
        held: set[str],
        volumes: pd.DataFrame | None,
        modes: list[str],
    ) -> list[Signal]:
        """Run each model and keep the strongest signal per underlying."""
        best: dict[str, Signal] = {}
        prior_name, prior_modes = self.cfg.name, list(self.cfg.ensemble_modes)
        try:
            for mode in modes:
                self.cfg.name = mode
                self.cfg.ensemble_modes = []
                for sig in self._generate_single(panel, asof, held, volumes, mode):
                    sig.source = mode
                    prev = best.get(sig.underlying)
                    if prev is None or sig.momentum > prev.momentum:
                        best[sig.underlying] = sig
        finally:
            self.cfg.name = prior_name
            self.cfg.ensemble_modes = prior_modes
        out = list(best.values())
        out.sort(key=lambda s: s.momentum, reverse=True)
        return out

    def _risk_budget_pcts(self, source: str = "") -> tuple[float, float, int]:
        """Return (risk_per_trade, max_portfolio_risk, max_positions)."""
        mode = (source or self.cfg.name or "").lower()
        if mode in AGGRESSIVE_MODES or self.cfg.is_aggressive():
            # Same 4-slot MIDAS book, ~2× dollars per trade (extra slots hurt 2026).
            return (
                max(self.cfg.risk_per_trade_pct, 0.10),
                max(self.cfg.max_portfolio_risk_pct, 0.30),
                self.cfg.max_positions,
            )
        return (
            self.cfg.risk_per_trade_pct,
            self.cfg.max_portfolio_risk_pct,
            self.cfg.max_positions,
        )

    def size_contracts(
        self, equity: float, risk_per_contract: float, source: str = ""
    ) -> int:
        if risk_per_contract <= 0:
            return 0
        risk_pct, port_pct, _ = self._risk_budget_pcts(source)
        risk_budget = equity * risk_pct
        remaining = equity * port_pct - self.open_risk()
        budget = max(0.0, min(risk_budget, remaining))
        return int(budget // risk_per_contract)

    def open_from_signal(self, signal: Signal, asof: date, equity: float) -> Position | None:
        source = signal.source or (
            self.cfg.active_modes()[0] if self.cfg.active_modes() else ""
        )
        _, _, max_pos = self._risk_budget_pcts(source)
        if len(self.open_positions) >= max_pos:
            return None

        if signal.structure == "credit":
            risk_per = max(signal.width - signal.debit_ask, 0.05) * 100.0
        else:
            risk_per = signal.debit_ask * 100.0

        contracts = self.size_contracts(equity, risk_per, source)
        if contracts < 1:
            return None

        right = "C" if signal.spread_type == "call" else "P"
        self._seq += 1
        pos = Position(
            id=f"P{self._seq:04d}",
            underlying=signal.underlying,
            opened_on=asof,
            long_call=SpreadLeg(
                right=right,
                strike=signal.long_strike,
                side="buy",
                entry_price=signal.long_ask,
                dte_at_entry=signal.dte,
            ),
            short_call=SpreadLeg(
                right=right,
                strike=signal.short_strike,
                side="sell",
                entry_price=signal.short_bid,
                dte_at_entry=signal.dte,
            ),
            contracts=contracts,
            debit_paid=signal.debit_ask,
            max_risk=risk_per * contracts,
            spread_type=signal.spread_type,
            structure=signal.structure,
            source=source,
        )
        self.positions.append(pos)
        return pos

    def mark_spread(self, pos: Position, spot: float, asof: date) -> float:
        """
        Debit: credit received if closing (long.bid - short.ask).
        Credit: debit paid if closing (short.ask - long.bid).
        """
        elapsed = (asof - pos.opened_on).days
        dte = max(pos.long_call.dte_at_entry - elapsed, 0)
        right = pos.long_call.right or ("C" if pos.spread_type == "call" else "P")
        long_q = make_quote(
            pos.underlying,
            spot,
            pos.long_call.strike,
            dte,
            self.cfg.risk_free_rate,
            self.cfg.iv_annual,
            right,
            self.cfg.bid_ask_spread_pct,
        )
        short_q = make_quote(
            pos.underlying,
            spot,
            pos.short_call.strike,
            dte,
            self.cfg.risk_free_rate,
            self.cfg.iv_annual,
            right,
            self.cfg.bid_ask_spread_pct,
        )
        if getattr(pos, "structure", "debit") == "credit":
            return short_q.ask - long_q.bid
        return long_q.bid - short_q.ask

    def position_mtm(self, pos: Position, spot: float, asof: date) -> float:
        """Dollar MTM contribution to equity for one open position."""
        mark = self.mark_spread(pos, spot, asof)
        if getattr(pos, "structure", "debit") == "credit":
            # cash already includes credit; subtract cost-to-close
            return -mark * 100.0 * pos.contracts
        return mark * 100.0 * pos.contracts

    def maybe_exit(self, pos: Position, spot: float, asof: date) -> bool:
        if pos.status != "open":
            return False
        if not (spot > 0):
            return False

        elapsed = (asof - pos.opened_on).days
        dte = max(pos.long_call.dte_at_entry - elapsed, 0)
        mark = self.mark_spread(pos, spot, asof)
        structure = getattr(pos, "structure", "debit")

        if structure == "credit":
            # Profit when cost-to-close falls vs credit received.
            if pos.debit_paid <= 0:
                return False
            pnl_pct = (pos.debit_paid - mark) / pos.debit_paid
        else:
            pnl_pct = (mark - pos.debit_paid) / pos.debit_paid

        reason = ""
        if pos.source == "pelosi":
            from .congress_trades import disclosed_sale_after

            if disclosed_sale_after(pos.underlying, pos.opened_on, asof):
                reason = "pelosi_sale"
            elif pnl_pct <= -self.cfg.stop_loss_pct:
                reason = "stop_loss"
            elif dte <= self.cfg.min_dte_to_hold:
                reason = "time_exit"
        elif pnl_pct >= self.cfg.take_profit_pct:
            reason = "take_profit"
        elif pnl_pct <= -self.cfg.stop_loss_pct:
            reason = "stop_loss"
        elif dte <= self.cfg.min_dte_to_hold:
            reason = "time_exit"

        if not reason:
            return False

        pos.status = "closed"
        pos.closed_on = asof
        pos.exit_credit = mark
        if structure == "credit":
            pos.pnl = (pos.debit_paid - mark) * 100.0 * pos.contracts
        else:
            pos.pnl = (mark - pos.debit_paid) * 100.0 * pos.contracts
        pos.exit_reason = reason
        return True

    def close_now(self, pos: Position, spot: float, asof: date, reason: str) -> bool:
        """Close immediately when the desk switches models or the book changes."""
        if pos.status != "open":
            return False
        structure = getattr(pos, "structure", "debit")
        mark = self.mark_spread(pos, spot, asof) if spot > 0 else float(pos.debit_paid)
        pos.status = "closed"
        pos.closed_on = asof
        pos.exit_credit = mark
        if structure == "credit":
            pos.pnl = (pos.debit_paid - mark) * 100.0 * pos.contracts
        else:
            pos.pnl = (mark - pos.debit_paid) * 100.0 * pos.contracts
        pos.exit_reason = reason
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "positions": [
                p.__dict__
                | {
                    "long_call": p.long_call.__dict__,
                    "short_call": p.short_call.__dict__,
                    "opened_on": p.opened_on.isoformat(),
                    "closed_on": p.closed_on.isoformat() if p.closed_on else None,
                }
                for p in self.positions
            ],
            "seq": self._seq,
        }
