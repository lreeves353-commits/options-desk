"""Paper-trading loop using the same synthetic option model as the backtest."""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
import yfinance as yf

from .day_trading import DayConfig, DayPosition, DayTrader
from .history import append_equity
from .market_data import last_finite_price, map_ticker
from .options_pricing import make_quote, strike_for_delta
from .strategy import MomentumBullCallSpread, StrategyConfig


def _load_state(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def _save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, default=str))


def latest_market(
    symbols: list[str], lookback_days: int = 60
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # Calendar days ≈ trading days × 1.5 so IV-rank warm-ups have enough bars.
    period_days = max(int(lookback_days * 1.6) + 20, lookback_days + 10)
    symbols = [map_ticker(sym) for sym in symbols if map_ticker(sym)]
    data = yf.download(
        symbols,
        period=f"{period_days}d",
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    if isinstance(data.columns, pd.MultiIndex):
        closes = data["Close"].copy()
        volumes = data["Volume"].copy()
        opens = data["Open"].copy()
        highs = data["High"].copy()
        lows = data["Low"].copy()
    else:
        closes = data[["Close"]].copy()
        closes.columns = symbols[:1]
        volumes = data[["Volume"]].copy()
        volumes.columns = symbols[:1]
        opens = data[["Open"]].copy()
        opens.columns = symbols[:1]
        highs = data[["High"]].copy()
        highs.columns = symbols[:1]
        lows = data[["Low"]].copy()
        lows.columns = symbols[:1]
    for frame in (closes, volumes, opens, highs, lows):
        frame.index = pd.to_datetime(frame.index).tz_localize(None)
    closes = closes.dropna(how="all").dropna(axis=1, how="all")
    volumes = volumes.reindex(index=closes.index, columns=closes.columns).fillna(0.0)
    opens = opens.reindex(index=closes.index, columns=closes.columns)
    highs = highs.reindex(index=closes.index, columns=closes.columns)
    lows = lows.reindex(index=closes.index, columns=closes.columns)
    return closes, volumes, opens, highs, lows


def latest_closes(symbols: list[str], lookback_days: int = 60) -> pd.DataFrame:
    closes, *_ = latest_market(symbols, lookback_days)
    return closes


def run_paper_once(
    symbols: list[str],
    starting_capital: float,
    strategy_cfg: StrategyConfig,
    state_file: str,
    equity_history_file: str | None = None,
) -> dict:
    path = Path(state_file)
    state = _load_state(path)

    strat = MomentumBullCallSpread(strategy_cfg)
    cash = float(state.get("cash", starting_capital))
    strat._seq = int(state.get("seq", 0))

    # Restore open positions (minimal fields needed to mark/exit).
    from .strategy import Position, SpreadLeg

    for raw in state.get("open_positions", []):
        long_leg = SpreadLeg(**raw["long_call"])
        spread_type = raw.get("spread_type") or (
            "put" if long_leg.right == "P" else "call"
        )
        strat.positions.append(
            Position(
                id=raw["id"],
                underlying=raw["underlying"],
                opened_on=date.fromisoformat(raw["opened_on"]),
                long_call=long_leg,
                short_call=SpreadLeg(**raw["short_call"]),
                contracts=raw["contracts"],
                debit_paid=raw["debit_paid"],
                max_risk=raw["max_risk"],
                spread_type=spread_type,
                structure=raw.get("structure", "debit"),
                source=raw.get("source", ""),
                status="open",
            )
        )

    lookback = max(
        strategy_cfg.min_history_bars(),
        strategy_cfg.lookback_days,
        strategy_cfg.midas_lookback,
        strategy_cfg.ma_slow,
    ) + 5
    panel, volumes, _, _, _ = latest_market(symbols, lookback)
    if panel.empty:
        raise RuntimeError("Could not fetch market data for paper trading")

    ts = panel.index[-1]
    asof = ts.date()
    actions: list[str] = []
    allowed = set(panel.columns)

    # Drop leftovers from a prior universe so marks/exits never touch missing names.
    for pos in list(strat.open_positions):
        if pos.underlying in allowed:
            continue
        pos.status = "closed"
        pos.closed_on = asof
        pos.exit_credit = pos.debit_paid
        pos.pnl = 0.0
        pos.exit_reason = "universe_change"
        actions.append(f"DROP {pos.id} {pos.underlying} reason=universe_change")

    copy_only = strategy_cfg.active_modes() == ["pelosi"]
    if copy_only:
        for pos in list(strat.open_positions):
            if getattr(pos, "source", "") == "pelosi":
                continue
            spot = last_finite_price(panel[pos.underlying]) if pos.underlying in panel.columns else 0.0
            if not strat.close_now(pos, spot, asof, "model_change"):
                continue
            if getattr(pos, "structure", "debit") == "credit":
                cash -= pos.exit_credit * 100.0 * pos.contracts
            else:
                cash += pos.exit_credit * 100.0 * pos.contracts
            actions.append(
                f"CLOSE {pos.id} {pos.underlying} pnl={pos.pnl:.2f} reason=model_change"
            )

    for pos in list(strat.open_positions):
        spot = last_finite_price(panel[pos.underlying])
        if strat.maybe_exit(pos, spot, asof):
            if getattr(pos, "structure", "debit") == "credit":
                cash -= pos.exit_credit * 100.0 * pos.contracts
            else:
                cash += pos.exit_credit * 100.0 * pos.contracts
            actions.append(
                f"CLOSE {pos.id} {pos.underlying} pnl={pos.pnl:.2f} reason={pos.exit_reason}"
            )

    held = {p.underlying for p in strat.open_positions}
    mtm = 0.0
    for pos in strat.open_positions:
        spot = last_finite_price(panel[pos.underlying])
        mtm += strat.position_mtm(pos, spot, asof)
    equity = cash + mtm

    # Build a mini panel for signal generation (need history).
    hist_panel = panel.dropna(how="all").dropna(axis=1, how="all")
    hist_vol = volumes.reindex(hist_panel.index).fillna(0.0)
    min_bars = strategy_cfg.min_history_bars()
    if len(hist_panel) > min_bars:
        for signal in strat.generate_signals(
            hist_panel, hist_panel.index[-1], held, volumes=hist_vol
        ):
            _, _, max_pos = strat._risk_budget_pcts(
                signal.source or strategy_cfg.name
            )
            if len(strat.open_positions) >= max_pos:
                break
            pos = strat.open_from_signal(signal, asof, equity)
            if pos is None:
                continue
            premium = pos.debit_paid * 100.0 * pos.contracts
            if pos.structure == "credit":
                cash += premium
            else:
                if premium > cash:
                    pos.status = "cancelled"
                    continue
                cash -= premium
            held.add(pos.underlying)
            kind = (pos.spread_type or "call").upper()
            struct = (pos.structure or "debit").upper()
            label = "credit" if pos.structure == "credit" else "debit"
            src = f" [{pos.source}]" if getattr(pos, "source", "") else ""
            actions.append(
                f"OPEN {pos.id}{src} {pos.underlying} {struct} {kind} "
                f"{pos.long_call.strike}/{pos.short_call.strike} "
                f"x{pos.contracts} {label}={pos.debit_paid:.2f}"
            )
            equity = cash

    mtm = 0.0
    open_dump = []
    for pos in strat.open_positions:
        spot = last_finite_price(panel[pos.underlying])
        mark = strat.mark_spread(pos, spot, asof)
        mtm += strat.position_mtm(pos, spot, asof)
        open_dump.append(
            {
                "id": pos.id,
                "underlying": pos.underlying,
                "opened_on": pos.opened_on.isoformat(),
                "spread_type": pos.spread_type,
                "structure": getattr(pos, "structure", "debit"),
                "source": getattr(pos, "source", ""),
                "long_call": pos.long_call.__dict__,
                "short_call": pos.short_call.__dict__,
                "contracts": pos.contracts,
                "debit_paid": pos.debit_paid,
                "max_risk": pos.max_risk,
                "mark": mark,
            }
        )

    closed = [
        {
            "id": p.id,
            "underlying": p.underlying,
            "spread_type": p.spread_type,
            "structure": getattr(p, "structure", "debit"),
            "source": getattr(p, "source", ""),
            "pnl": p.pnl,
            "exit_reason": p.exit_reason,
            "closed_on": p.closed_on.isoformat() if p.closed_on else None,
        }
        for p in strat.positions
        if p.status == "closed"
    ]
    prior_closed = state.get("closed_positions", [])
    # Keep history; avoid dupes by id.
    known = {c["id"] for c in prior_closed}
    for c in closed:
        if c["id"] not in known:
            prior_closed.append(c)

    equity = cash + mtm
    snapshot = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "asof": asof.isoformat(),
        "cash": cash,
        "equity": equity,
        "seq": strat._seq,
        "open_positions": open_dump,
        "closed_positions": prior_closed,
        "actions": actions,
        "status": "running",
        "last_error": None,
    }
    _save_state(path, snapshot)
    if equity_history_file:
        append_equity(
            equity_history_file,
            equity=equity,
            cash=cash,
            open_positions=len(open_dump),
            source="paper",
        )
    return snapshot


def run_day_paper_once(
    symbols: list[str],
    starting_capital: float,
    day_cfg: DayConfig,
    state_file: str,
    equity_history_file: str | None = None,
) -> dict:
    path = Path(state_file)
    state = _load_state(path)

    trader = DayTrader(day_cfg)
    cash = float(state.get("cash", starting_capital))
    trader._seq = int(state.get("seq", 0))

    for raw in state.get("open_positions", []):
        if "shares" not in raw and "long_call" in raw:
            # Leftover options state — skip; day book starts clean.
            continue
        trader.positions.append(
            DayPosition(
                id=raw["id"],
                underlying=raw["underlying"],
                side=raw.get("side", "long"),
                shares=int(raw["shares"]),
                entry_price=float(raw["entry_price"]),
                opened_on=date.fromisoformat(raw["opened_on"]),
                source=raw.get("source", ""),
                status="open",
            )
        )

    lookback = day_cfg.min_history_bars() + 5
    panel, volumes, opens, highs, lows = latest_market(symbols, lookback)
    if panel.empty:
        raise RuntimeError("Could not fetch market data for day paper trading")

    ts = panel.index[-1]
    asof = ts.date()
    actions: list[str] = []
    allowed = set(panel.columns)

    for pos in list(trader.open_positions):
        if pos.underlying in allowed:
            continue
        pos.status = "closed"
        pos.closed_on = asof
        pos.exit_price = pos.entry_price
        pos.pnl = 0.0
        pos.exit_reason = "universe_change"
        actions.append(f"DROP {pos.id} {pos.underlying} reason=universe_change")

    copy_only = day_cfg.active_modes() == ["day_pelosi"]
    if copy_only:
        for pos in list(trader.open_positions):
            if pos.source == "day_pelosi":
                continue
            spot = last_finite_price(panel[pos.underlying]) if pos.underlying in panel.columns else 0.0
            if not trader.close_now(pos, spot, asof, "model_change"):
                continue
            proceeds = float(pos.exit_price or 0.0) * pos.shares
            if pos.side == "long":
                cash += proceeds
            else:
                cash -= proceeds
            actions.append(
                f"CLOSE {pos.id} {pos.underlying} {pos.side} "
                f"pnl={pos.pnl:.2f} reason=model_change"
            )

    for pos in list(trader.open_positions):
        spot = last_finite_price(panel[pos.underlying])
        if trader.maybe_exit(pos, spot, asof):
            proceeds = float(pos.exit_price or 0.0) * pos.shares
            if pos.side == "long":
                cash += proceeds
            else:
                cash -= proceeds
            actions.append(
                f"CLOSE {pos.id} {pos.underlying} {pos.side} "
                f"pnl={pos.pnl:.2f} reason={pos.exit_reason}"
            )

    held = {p.underlying for p in trader.open_positions}
    mtm = sum(
        trader.position_mtm(p, last_finite_price(panel[p.underlying]))
        for p in trader.open_positions
    )
    equity = cash + mtm

    hist_panel = panel.dropna(how="all").dropna(axis=1, how="all")
    hist_vol = volumes.reindex(hist_panel.index).fillna(0.0)
    hist_open = opens.reindex(hist_panel.index)
    hist_high = highs.reindex(hist_panel.index)
    hist_low = lows.reindex(hist_panel.index)
    min_bars = day_cfg.min_history_bars()
    if len(hist_panel) > min_bars and not trader.hit_daily_loss_limit(equity, asof):
        for signal in trader.generate_signals(
            hist_panel,
            hist_panel.index[-1],
            held,
            volumes=hist_vol,
            opens=hist_open,
            highs=hist_high,
            lows=hist_low,
        ):
            if len(trader.open_positions) >= day_cfg.max_positions:
                break
            pos = trader.open_from_signal(signal, asof, equity)
            if pos is None:
                continue
            notional = pos.entry_price * pos.shares
            if pos.side == "long":
                if notional > cash:
                    pos.status = "cancelled"
                    continue
                cash -= notional
            else:
                cash += notional
            held.add(pos.underlying)
            src = f" [{pos.source}]" if pos.source else ""
            actions.append(
                f"OPEN {pos.id}{src} {pos.underlying} {pos.side.upper()} "
                f"x{pos.shares} @{pos.entry_price:.2f}"
            )
            mtm = sum(
                trader.position_mtm(p, last_finite_price(panel[p.underlying]))
                for p in trader.open_positions
            )
            equity = cash + mtm

    open_dump = []
    mtm = 0.0
    for pos in trader.open_positions:
        spot = last_finite_price(panel[pos.underlying])
        mark = trader.mark_price(pos, spot)
        mtm += trader.position_mtm(pos, spot)
        open_dump.append(
            {
                "id": pos.id,
                "underlying": pos.underlying,
                "side": pos.side,
                "spread_type": pos.side,
                "structure": "equity",
                "source": pos.source,
                "shares": pos.shares,
                "contracts": pos.shares,
                "entry_price": pos.entry_price,
                "debit_paid": pos.entry_price,
                "opened_on": pos.opened_on.isoformat(),
                "mark": mark,
            }
        )

    closed = [
        {
            "id": p.id,
            "underlying": p.underlying,
            "side": p.side,
            "spread_type": p.side,
            "structure": "equity",
            "source": p.source,
            "pnl": p.pnl,
            "exit_reason": p.exit_reason,
            "closed_on": p.closed_on.isoformat() if p.closed_on else None,
        }
        for p in trader.positions
        if p.status == "closed"
    ]
    prior_closed = state.get("closed_positions", [])
    known = {c["id"] for c in prior_closed}
    for c in closed:
        if c["id"] not in known:
            prior_closed.append(c)

    equity = cash + mtm
    snapshot = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "asof": asof.isoformat(),
        "method": "day",
        "cash": cash,
        "equity": equity,
        "seq": trader._seq,
        "open_positions": open_dump,
        "closed_positions": prior_closed,
        "actions": actions,
        "status": "running",
        "last_error": None,
    }
    _save_state(path, snapshot)
    if equity_history_file:
        append_equity(
            equity_history_file,
            equity=equity,
            cash=cash,
            open_positions=len(open_dump),
            source="paper",
        )
    return snapshot


def preview_chain(symbol: str, cfg: StrategyConfig, spread_type: str = "call") -> dict:
    """Helper: show the synthetic strikes the bot would use today."""
    t = yf.Ticker(symbol)
    hist = t.history(period="5d")
    if hist.empty:
        raise ValueError(f"No spot for {symbol}")
    spot = float(hist["Close"].iloc[-1])
    step = 1.0 if spot >= 50 else 0.5
    right = "C" if spread_type == "call" else "P"
    long_k = strike_for_delta(
        spot, cfg.long_delta, cfg.dte_target, cfg.risk_free_rate, cfg.iv_annual, right, step
    )
    short_k = strike_for_delta(
        spot, cfg.short_delta, cfg.dte_target, cfg.risk_free_rate, cfg.iv_annual, right, step
    )
    if right == "C":
        if short_k <= long_k:
            short_k = long_k + step
    else:
        if long_k <= short_k:
            long_k = short_k + step
    long_q = make_quote(
        symbol, spot, long_k, cfg.dte_target, cfg.risk_free_rate, cfg.iv_annual, right, cfg.bid_ask_spread_pct
    )
    short_q = make_quote(
        symbol, spot, short_k, cfg.dte_target, cfg.risk_free_rate, cfg.iv_annual, right, cfg.bid_ask_spread_pct
    )
    return {
        "symbol": symbol,
        "spot": spot,
        "spread_type": spread_type,
        "long": long_q.__dict__,
        "short": short_q.__dict__,
        "debit_ask": long_q.ask - short_q.bid,
    }