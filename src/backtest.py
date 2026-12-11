"""Event-driven backtest for call and put debit spreads."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date

import numpy as np
import pandas as pd

from .market_data import aligned_close_panel, aligned_volume_panel, load_universe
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
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    fetch_start = (pd.Timestamp(start) - pd.Timedelta(days=warm_days)).strftime("%Y-%m-%d")
    histories = load_universe(symbols, fetch_start, end)
    panel = aligned_close_panel(histories)
    volumes = aligned_volume_panel(histories).reindex(panel.index).fillna(0.0)
    if panel.empty:
        raise ValueError("No overlapping price history for universe")
    return panel, volumes, pd.Timestamp(start)


def _run_backtest_on_panel(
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
    for i, ts in enumerate(dates):
        asof: date = ts.date()
        trading = ts >= trade_start

        # Mark / exit open positions first (only once the sim window starts).
        if trading:
            for pos in list(strat.open_positions):
                spot = float(panel.loc[ts, pos.underlying])
                closed = strat.maybe_exit(pos, spot, asof)
                if closed:
                    if getattr(pos, "structure", "debit") == "credit":
                        cash -= pos.exit_credit * 100.0 * pos.contracts
                    else:
                        cash += pos.exit_credit * 100.0 * pos.contracts

        # Open new positions on rebalance days inside the requested window.
        if trading and i % max(rebalance_every_n_days, 1) == 0:
            held = {p.underlying for p in strat.open_positions}
            mtm = sum(
                strat.position_mtm(p, float(panel.loc[ts, p.underlying]), asof)
                for p in strat.open_positions
            )
            equity = cash + mtm

            for signal in strat.generate_signals(panel, ts, held, volumes=volumes):
                if len(strat.open_positions) >= strategy_cfg.max_positions:
                    break
                mtm = sum(
                    strat.position_mtm(p, float(panel.loc[ts, p.underlying]), asof)
                    for p in strat.open_positions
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

        mtm = sum(
            strat.position_mtm(p, float(panel.loc[ts, p.underlying]), asof)
            for p in strat.open_positions
        )
        equity_rows.append((ts, cash + mtm, cash, len(strat.open_positions)))

    if not equity_rows:
        raise ValueError("No trading days in the selected window after warm-up")

    # Force-close anything still open on last day.
    last_ts = dates[-1]
    last_day = last_ts.date()
    for pos in list(strat.open_positions):
        spot = float(panel.loc[last_ts, pos.underlying])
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
    panel, volumes, trade_start = _load_panels(symbols, start, end, warm_days)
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
    panel, volumes, trade_start = _load_panels(symbols, start, end, warm_days)

    results: list[dict] = []
    for mode in modes:
        cfg = replace(base_cfg, name=mode, ensemble_modes=[])
        result = _run_backtest_on_panel(
            panel,
            volumes,
            trade_start,
            starting_capital,
            cfg,
            rebalance_every_n_days=rebalance_every_n_days,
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