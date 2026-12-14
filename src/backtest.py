"""Event-driven backtest for call and put debit spreads."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date

import numpy as np
import pandas as pd

from .day_trading import (
    DAY_STRATEGY_CHOICES,
    DayConfig,
    DayTrader,
    normalize_day_modes,
)
from .market_data import (
    aligned_close_panel,
    aligned_field_panel,
    aligned_volume_panel,
    last_finite_price,
    load_universe,
)
from .options_metrics import iv_cache_context
from .strategy import (
    STRATEGY_CHOICES,
    MomentumBullCallSpread,
    StrategyConfig,
    normalize_modes,
)


@dataclass
class BacktestResult:
    equity_curve: pd.Series
    trades: pd.DataFrame
    metrics: dict[str, float]
    daily: pd.DataFrame = field(default_factory=pd.DataFrame)


def _max_drawdown(equity: pd.Series) -> float:
    peak = equity.cummax()
    dd = equity / peak - 1.0
    return float(dd.min())


def compute_metrics(equity: pd.Series, trades: pd.DataFrame, starting: float) -> dict[str, float]:
    rets = equity.pct_change().dropna()
    total_return = float(equity.iloc[-1] / starting - 1.0)
    years = max((equity.index[-1] - equity.index[0]).days / 365.25, 1e-9)
    cagr = float((equity.iloc[-1] / starting) ** (1 / years) - 1.0) if equity.iloc[-1] > 0 else -1.0
    vol = float(rets.std() * np.sqrt(252)) if len(rets) else 0.0
    sharpe = float((rets.mean() * 252) / vol) if vol > 1e-12 else 0.0
    win_rate = float((trades["pnl"] > 0).mean()) if len(trades) else 0.0
    avg_pnl = float(trades["pnl"].mean()) if len(trades) else 0.0
    return {
        "starting_capital": starting,
        "ending_capital": float(equity.iloc[-1]),
        "total_return_pct": total_return * 100.0,
        "cagr_pct": cagr * 100.0,
        "max_drawdown_pct": _max_drawdown(equity) * 100.0,
        "volatility_pct": vol * 100.0,
        "sharpe": sharpe,
        "trades": float(len(trades)),
        "win_rate_pct": win_rate * 100.0,
        "avg_trade_pnl": avg_pnl,
        "years": years,
    }


def _load_panels(
    symbols: list[str],
    start: str,
    end: str,
    warm_days: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    fetch_start = (pd.Timestamp(start) - pd.Timedelta(days=warm_days)).strftime("%Y-%m-%d")
    histories = load_universe(symbols, fetch_start, end)
    panel = aligned_close_panel(histories)
    volumes = aligned_volume_panel(histories).reindex(panel.index).fillna(0.0)
    opens = aligned_field_panel(histories, "Open").reindex(panel.index)
    highs = aligned_field_panel(histories, "High").reindex(panel.index)
    lows = aligned_field_panel(histories, "Low").reindex(panel.index)
    if panel.empty:
        raise ValueError("No overlapping price history for universe")
    return panel, volumes, pd.Timestamp(start), opens, highs, lows


def _run_backtest_on_panel_uncached(
    panel: pd.DataFrame,
    volumes: pd.DataFrame,
    trade_start: pd.Timestamp,
    starting_capital: float,
    strategy_cfg: StrategyConfig,
    rebalance_every_n_days: int = 1,
) -> BacktestResult:
    strat = MomentumBullCallSpread(strategy_cfg)
    cash = starting_capital
    equity_rows: list[tuple[pd.Timestamp, float, float, int]] = []

    dates = list(panel.index)
    price = panel.to_numpy(dtype=float, copy=False)
    col_of = {c: j for j, c in enumerate(panel.columns)}
    reb = max(rebalance_every_n_days, 1)
    _, _, max_pos = strat._risk_budget_pcts()

    for i, ts in enumerate(dates):
        asof: date = ts.date()
        trading = ts >= trade_start
        row = price[i]

        def spot_of(sym: str) -> float:
            val = float(row[col_of[sym]])
            if np.isfinite(val) and val > 0:
                return val
            return last_finite_price(panel[sym].iloc[: i + 1])

        # Mark / exit open positions first (only once the sim window starts).
        if trading:
            opens = strat.open_positions
            if opens:
                for pos in list(opens):
                    closed = strat.maybe_exit(pos, spot_of(pos.underlying), asof)
                    if closed:
                        if getattr(pos, "structure", "debit") == "credit":
                            cash -= pos.exit_credit * 100.0 * pos.contracts
                        else:
                            cash += pos.exit_credit * 100.0 * pos.contracts

        # Open new positions on rebalance days inside the requested window.
        if trading and i % reb == 0:
            opens = strat.open_positions
            if len(opens) < max_pos:
                held = {p.underlying for p in opens}
                mtm = sum(
                    strat.position_mtm(p, spot_of(p.underlying), asof) for p in opens
                )
                equity = cash + mtm

                # Pass history truncated through today — O(1) view, faster indicators.
                hist_panel = panel.iloc[: i + 1]
                hist_vol = volumes.iloc[: i + 1]
                for signal in strat.generate_signals(
                    hist_panel, ts, held, volumes=hist_vol
                ):
                    if len(strat.open_positions) >= max_pos:
                        break
                    opens = strat.open_positions
                    mtm = sum(
                        strat.position_mtm(p, spot_of(p.underlying), asof) for p in opens
                    )
                    equity = cash + mtm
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

        if not trading:
            continue

        opens = strat.open_positions
        if opens:
            mtm = sum(strat.position_mtm(p, spot_of(p.underlying), asof) for p in opens)
        else:
            mtm = 0.0
        equity_rows.append((ts, cash + mtm, cash, len(opens)))

    if not equity_rows:
        raise ValueError("No trading days in the selected window after warm-up")

    # Force-close anything still open on last day.
    last_day = dates[-1].date()
    last_row = price[-1]
    for pos in list(strat.open_positions):
        spot = spot_of(pos.underlying)
        if not np.isfinite(spot) or spot <= 0:
            spot = last_finite_price(panel[pos.underlying])
        mark = strat.mark_spread(pos, spot, last_day)
        pos.status = "closed"
        pos.closed_on = last_day
        pos.exit_credit = mark
        if getattr(pos, "structure", "debit") == "credit":
            pos.pnl = (pos.debit_paid - mark) * 100.0 * pos.contracts
            cash -= mark * 100.0 * pos.contracts
        else:
            pos.pnl = (mark - pos.debit_paid) * 100.0 * pos.contracts
            cash += mark * 100.0 * pos.contracts
        pos.exit_reason = "backtest_end"

    equity_curve = pd.Series(
        {ts: eq for ts, eq, _, _ in equity_rows},
        name="equity",
    )
    # Patch final equity after forced closes.
    equity_curve.iloc[-1] = cash

    trade_rows = []
    for p in strat.positions:
        if p.status != "closed":
            continue
        trade_rows.append(
            {
                "id": p.id,
                "underlying": p.underlying,
                "spread_type": p.spread_type,
                "structure": getattr(p, "structure", "debit"),
                "source": getattr(p, "source", ""),
                "opened_on": p.opened_on,
                "closed_on": p.closed_on,
                "long_strike": p.long_call.strike,
                "short_strike": p.short_call.strike,
                "contracts": p.contracts,
                "debit": p.debit_paid,
                "exit_credit": p.exit_credit,
                "pnl": p.pnl,
                "exit_reason": p.exit_reason,
            }
        )
    trades = pd.DataFrame(trade_rows)
    daily = pd.DataFrame(
        equity_rows,
        columns=["date", "equity", "cash", "open_positions"],
    ).set_index("date")

    metrics = compute_metrics(equity_curve, trades, starting_capital)
    return BacktestResult(
        equity_curve=equity_curve,
        trades=trades,
        metrics=metrics,
        daily=daily,
    )


def _run_backtest_on_panel(
    panel: pd.DataFrame,
    volumes: pd.DataFrame,
    trade_start: pd.Timestamp,
    starting_capital: float,
    strategy_cfg: StrategyConfig,
    rebalance_every_n_days: int = 1,
    use_iv_cache: bool = True,
) -> BacktestResult:
    if use_iv_cache:
        with iv_cache_context(panel):
            return _run_backtest_on_panel_uncached(
                panel,
                volumes,
                trade_start,
                starting_capital,
                strategy_cfg,
                rebalance_every_n_days=rebalance_every_n_days,
            )
    return _run_backtest_on_panel_uncached(
        panel,
        volumes,
        trade_start,
        starting_capital,
        strategy_cfg,
        rebalance_every_n_days=rebalance_every_n_days,
    )


def run_backtest(
    symbols: list[str],
    start: str,
    end: str,
    starting_capital: float,
    strategy_cfg: StrategyConfig,
    rebalance_every_n_days: int = 1,
) -> BacktestResult:
    # Fetch extra history so long lookbacks (e.g. 200-day MA) are warm at `start`.
    warm_days = max(strategy_cfg.min_history_bars() * 2, 420)
    panel, volumes, trade_start, _, _, _ = _load_panels(symbols, start, end, warm_days)
    return _run_backtest_on_panel(
        panel,
        volumes,
        trade_start,
        starting_capital,
        strategy_cfg,
        rebalance_every_n_days=rebalance_every_n_days,
    )


def run_compare_backtests(
    symbols: list[str],
    start: str,
    end: str,
    starting_capital: float,
    base_cfg: StrategyConfig,
    strategy_ids: list[str] | None = None,
    rebalance_every_n_days: int = 1,
) -> list[dict]:
    """Run each strategy independently on the same price history."""
    modes = normalize_modes(strategy_ids) if strategy_ids else []
    if not modes:
        modes = [k for k, _ in STRATEGY_CHOICES]
    labels = {k: v for k, v in STRATEGY_CHOICES}

    warm_days = max(
        replace(base_cfg, name=m, ensemble_modes=[]).min_history_bars() * 2 for m in modes
    )
    warm_days = max(warm_days, 420)
    panel, volumes, trade_start, _, _, _ = _load_panels(symbols, start, end, warm_days)

    results: list[dict] = []
    # One IV cache for the whole compare basket (shared price history).
    with iv_cache_context(panel):
        for mode in modes:
            cfg = replace(base_cfg, name=mode, ensemble_modes=[])
            result = _run_backtest_on_panel(
                panel,
                volumes,
                trade_start,
                starting_capital,
                cfg,
                rebalance_every_n_days=rebalance_every_n_days,
                use_iv_cache=False,  # already active
            )
            equity_points = [
                {
                    "ts": ts.isoformat() if hasattr(ts, "isoformat") else str(ts),
                    "equity": round(float(eq), 2),
                }
                for ts, eq in result.equity_curve.items()
            ]
            results.append(
                {
                    "id": mode,
                    "label": labels.get(mode, mode),
                    "metrics": result.metrics,
                    "equity_curve": equity_points,
                    "trades": int(result.metrics.get("trades", 0)),
                }
            )
    results.sort(key=lambda r: float(r["metrics"].get("total_return_pct", -1e9)), reverse=True)
    return results


def _run_day_backtest_on_panel(
    panel: pd.DataFrame,
    volumes: pd.DataFrame,
    trade_start: pd.Timestamp,
    starting_capital: float,
    day_cfg: DayConfig,
    rebalance_every_n_days: int = 1,
    opens: pd.DataFrame | None = None,
    highs: pd.DataFrame | None = None,
    lows: pd.DataFrame | None = None,
) -> BacktestResult:
    trader = DayTrader(day_cfg)
    cash = starting_capital
    equity_rows: list[tuple[pd.Timestamp, float, float, int]] = []

    dates = list(panel.index)
    price = panel.to_numpy(dtype=float, copy=False)
    col_of = {c: j for j, c in enumerate(panel.columns)}
    reb = max(rebalance_every_n_days, 1)
    max_pos = day_cfg.max_positions

    for i, ts in enumerate(dates):
        asof: date = ts.date()
        trading = ts >= trade_start
        row = price[i]

        def spot_of(sym: str) -> float:
            val = float(row[col_of[sym]])
            if np.isfinite(val) and val > 0:
                return val
            return last_finite_price(panel[sym].iloc[: i + 1])

        if trading:
            open_pos = trader.open_positions
            if open_pos:
                for pos in list(open_pos):
                    if trader.maybe_exit(pos, spot_of(pos.underlying), asof):
                        proceeds = float(pos.exit_price or 0.0) * pos.shares
                        if pos.side == "long":
                            cash += proceeds
                        else:
                            cash -= proceeds

        if trading and i % reb == 0:
            open_pos = trader.open_positions
            if len(open_pos) < max_pos:
                held = {p.underlying for p in open_pos}
                mtm = sum(trader.position_mtm(p, spot_of(p.underlying)) for p in open_pos)
                equity = cash + mtm
                if not trader.hit_daily_loss_limit(equity, asof):
                    hist_panel = panel.iloc[: i + 1]
                    hist_vol = volumes.iloc[: i + 1]
                    hist_open = opens.iloc[: i + 1] if opens is not None else None
                    hist_high = highs.iloc[: i + 1] if highs is not None else None
                    hist_low = lows.iloc[: i + 1] if lows is not None else None
                    for signal in trader.generate_signals(
                        hist_panel,
                        ts,
                        held,
                        volumes=hist_vol,
                        opens=hist_open,
                        highs=hist_high,
                        lows=hist_low,
                    ):
                        if len(trader.open_positions) >= max_pos:
                            break
                        open_pos = trader.open_positions
                        mtm = sum(
                            trader.position_mtm(p, spot_of(p.underlying)) for p in open_pos
                        )
                        equity = cash + mtm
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

        if not trading:
            continue

        open_pos = trader.open_positions
        mtm = (
            sum(trader.position_mtm(p, spot_of(p.underlying)) for p in open_pos)
            if open_pos
            else 0.0
        )
        equity_rows.append((ts, cash + mtm, cash, len(open_pos)))

    if not equity_rows:
        raise ValueError("No trading days in the selected window after warm-up")

    last_day = dates[-1].date()
    last_row = price[-1]
    for pos in list(trader.open_positions):
        spot = spot_of(pos.underlying)
        if not np.isfinite(spot) or spot <= 0:
            spot = last_finite_price(panel[pos.underlying])
        mark = trader.mark_price(pos, spot)
        pos.status = "closed"
        pos.closed_on = last_day
        pos.exit_price = mark
        if pos.side == "long":
            pos.pnl = (mark - pos.entry_price) * pos.shares
            cash += mark * pos.shares
        else:
            pos.pnl = (pos.entry_price - mark) * pos.shares
            cash -= mark * pos.shares
        pos.exit_reason = "backtest_end"

    equity_curve = pd.Series(
        {ts: eq for ts, eq, _, _ in equity_rows},
        name="equity",
    )
    equity_curve.iloc[-1] = cash

    trade_rows = []
    for p in trader.positions:
        if p.status != "closed":
            continue
        trade_rows.append(
            {
                "id": p.id,
                "underlying": p.underlying,
                "spread_type": p.side,
                "structure": "equity",
                "source": getattr(p, "source", ""),
                "opened_on": p.opened_on,
                "closed_on": p.closed_on,
                "long_strike": p.entry_price,
                "short_strike": p.exit_price,
                "contracts": p.shares,
                "debit": p.entry_price,
                "exit_credit": p.exit_price,
                "pnl": p.pnl,
                "exit_reason": p.exit_reason,
            }
        )
    trades = pd.DataFrame(trade_rows)
    daily = pd.DataFrame(
        equity_rows,
        columns=["date", "equity", "cash", "open_positions"],
    ).set_index("date")
    metrics = compute_metrics(equity_curve, trades, starting_capital)
    return BacktestResult(
        equity_curve=equity_curve,
        trades=trades,
        metrics=metrics,
        daily=daily,
    )


def run_day_backtest(
    symbols: list[str],
    start: str,
    end: str,
    starting_capital: float,
    day_cfg: DayConfig,
    rebalance_every_n_days: int = 1,
) -> BacktestResult:
    warm_days = max(day_cfg.min_history_bars() * 2, 120)
    panel, volumes, trade_start, opens, highs, lows = _load_panels(
        symbols, start, end, warm_days
    )
    return _run_day_backtest_on_panel(
        panel,
        volumes,
        trade_start,
        starting_capital,
        day_cfg,
        rebalance_every_n_days=rebalance_every_n_days,
        opens=opens,
        highs=highs,
        lows=lows,
    )


def run_compare_day_backtests(
    symbols: list[str],
    start: str,
    end: str,
    starting_capital: float,
    base_cfg: DayConfig,
    strategy_ids: list[str] | None = None,
    rebalance_every_n_days: int = 1,
) -> list[dict]:
    modes = normalize_day_modes(strategy_ids) if strategy_ids else []
    if not modes:
        modes = [k for k, _ in DAY_STRATEGY_CHOICES]
    labels = {k: v for k, v in DAY_STRATEGY_CHOICES}

    warm_days = max(
        replace(base_cfg, name=m, ensemble_modes=[]).min_history_bars() * 2 for m in modes
    )
    warm_days = max(warm_days, 120)
    panel, volumes, trade_start, opens, highs, lows = _load_panels(
        symbols, start, end, warm_days
    )

    results: list[dict] = []
    for mode in modes:
        cfg = replace(base_cfg, name=mode, ensemble_modes=[])
        result = _run_day_backtest_on_panel(
            panel,
            volumes,
            trade_start,
            starting_capital,
            cfg,
            rebalance_every_n_days=rebalance_every_n_days,
            opens=opens,
            highs=highs,
            lows=lows,
        )
        equity_points = [
            {
                "ts": ts.isoformat() if hasattr(ts, "isoformat") else str(ts),
                "equity": round(float(eq), 2),
            }
            for ts, eq in result.equity_curve.items()
        ]
        results.append(
            {
                "id": mode,
                "label": labels.get(mode, mode),
                "metrics": result.metrics,
                "equity_curve": equity_points,
                "trades": int(result.metrics.get("trades", 0)),
            }
        )
    results.sort(key=lambda r: float(r["metrics"].get("total_return_pct", -1e9)), reverse=True)
    return results