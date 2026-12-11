#!/usr/bin/env python3
"""CLI for paper options backtest and paper trading."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import yaml
from tabulate import tabulate

from src.backtest import run_backtest
from src.paper import preview_chain, run_paper_once
from src.strategy import StrategyConfig


def cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    cfg = load_config(args.config)
    web = cfg.get("web", {})
    uvicorn.run(
        "web.app:app",
        host=args.host or web.get("host", "0.0.0.0"),
        port=int(args.port or web.get("port", 8080)),
        reload=args.reload,
    )


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def strategy_from_config(cfg: dict, override: str | None = None) -> StrategyConfig:
    from src.strategy import DEFAULT_ENSEMBLE, STRATEGY_IDS, normalize_modes

    s = cfg["strategy"]
    name = (override or s.get("name") or "momentum").lower()
    modes = normalize_modes(s.get("ensemble_modes") or [])
    if name == "ensemble" and not modes:
        modes = list(DEFAULT_ENSEMBLE)
    if name in STRATEGY_IDS and not modes:
        modes = [name]
    if len(modes) > 1:
        name = "ensemble"
    return StrategyConfig(
        name=name,
        ensemble_modes=modes if len(modes) > 1 else [],
        lookback_days=s["lookback_days"],
        momentum_threshold=s["momentum_threshold"],
        midas_lookback=int(s.get("midas_lookback", 60)),
        midas_touch_pct=float(s.get("midas_touch_pct", 0.015)),
        ma_fast=int(s.get("ma_fast", 50)),
        ma_slow=int(s.get("ma_slow", 200)),
        rsi_period=int(s.get("rsi_period", 14)),
        rsi_oversold=float(s.get("rsi_oversold", 30)),
        rsi_overbought=float(s.get("rsi_overbought", 70)),
        bb_period=int(s.get("bb_period", 20)),
        bb_std=float(s.get("bb_std", 2.0)),
        pairs_lookback=int(s.get("pairs_lookback", 20)),
        pairs_min_spread=float(s.get("pairs_min_spread", 0.05)),
        vol_short=int(s.get("vol_short", 10)),
        vol_long=int(s.get("vol_long", 60)),
        vol_ratio_threshold=float(s.get("vol_ratio_threshold", 1.4)),
        quant_lookback=int(s.get("quant_lookback", 60)),
        quant_top_frac=float(s.get("quant_top_frac", 0.3)),
        iv_rank_min=float(s.get("iv_rank_min", 50)),
        sell_delta=float(s.get("sell_delta", 0.20)),
        wing_delta=float(s.get("wing_delta", 0.10)),
        dte_target=s["dte_target"],
        long_delta=s["long_delta"],
        short_delta=s["short_delta"],
        max_positions=s["max_positions"],
        risk_per_trade_pct=s["risk_per_trade_pct"],
        max_portfolio_risk_pct=s["max_portfolio_risk_pct"],
        take_profit_pct=s["take_profit_pct"],
        stop_loss_pct=s["stop_loss_pct"],
        min_dte_to_hold=s["min_dte_to_hold"],
        iv_annual=s["iv_annual"],
        use_dynamic_iv=bool(s.get("use_dynamic_iv", True)),
        bid_ask_spread_pct=s["bid_ask_spread_pct"],
        risk_free_rate=cfg.get("risk_free_rate", 0.045),
    )


def cmd_backtest(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    strat_cfg = strategy_from_config(cfg)
    bt = cfg["backtest"]
    start = args.start or bt["start"]
    end = args.end or bt["end"]

    print(f"Backtesting {strat_cfg.name} call+put debit spreads  {start} → {end}")
    print(f"Universe: {', '.join(cfg['universe'])}")
    print(f"Starting capital: ${cfg['starting_capital']:,.0f}\n")

    result = run_backtest(
        symbols=cfg["universe"],
        start=start,
        end=end,
        starting_capital=float(cfg["starting_capital"]),
        strategy_cfg=strat_cfg,
        rebalance_every_n_days=int(bt.get("rebalance_every_n_days", 1)),
    )

    m = result.metrics
    rows = [
        ["Starting capital", f"${m['starting_capital']:,.2f}"],
        ["Ending capital", f"${m['ending_capital']:,.2f}"],
        ["Total return", f"{m['total_return_pct']:.2f}%"],
        ["CAGR", f"{m['cagr_pct']:.2f}%"],
        ["Max drawdown", f"{m['max_drawdown_pct']:.2f}%"],
        ["Volatility (ann.)", f"{m['volatility_pct']:.2f}%"],
        ["Sharpe", f"{m['sharpe']:.2f}"],
        ["Trades", f"{int(m['trades'])}"],
        ["Win rate", f"{m['win_rate_pct']:.1f}%"],
        ["Avg trade P&L", f"${m['avg_trade_pnl']:.2f}"],
        ["Years", f"{m['years']:.2f}"],
    ]
    print(tabulate(rows, headers=["Metric", "Value"], tablefmt="simple"))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    result.equity_curve.to_csv(out_dir / "equity_curve.csv", header=True)
    if not result.trades.empty:
        result.trades.to_csv(out_dir / "trades.csv", index=False)
        print("\nRecent trades:")
        print(
            tabulate(
                result.trades.tail(12),
                headers="keys",
                tablefmt="simple",
                showindex=False,
                floatfmt=".2f",
            )
        )
    else:
        print("\nNo trades generated — try lowering momentum_threshold in config.yaml")

    with open(out_dir / "metrics.json", "w") as f:
        json.dump(m, f, indent=2)

    fig, ax = plt.subplots(figsize=(10, 4))
    result.equity_curve.plot(ax=ax, color="#1f4e79", linewidth=1.5)
    ax.set_title("Paper options bot — equity curve")
    ax.set_ylabel("Equity ($)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "equity_curve.png", dpi=140)
    plt.close(fig)
    print(f"\nWrote results to {out_dir}/")


def cmd_paper(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    strat_cfg = strategy_from_config(cfg)
    state_file = args.state or cfg["paper"]["state_file"]
    snap = run_paper_once(
        symbols=cfg["universe"],
        starting_capital=float(cfg["starting_capital"]),
        strategy_cfg=strat_cfg,
        state_file=state_file,
        equity_history_file=cfg["paper"].get("equity_history_file"),
    )
    print(json.dumps(snap, indent=2))


def cmd_preview(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    strat_cfg = strategy_from_config(cfg)
    print(json.dumps(preview_chain(args.symbol.upper(), strat_cfg), indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper options bot")
    parser.add_argument("--config", default="config.yaml")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_bt = sub.add_parser("backtest", help="Run historical synthetic-options backtest")
    p_bt.add_argument("--start", default=None)
    p_bt.add_argument("--end", default=None)
    p_bt.add_argument("--out", default="output")
    p_bt.set_defaults(func=cmd_backtest)

    p_paper = sub.add_parser("paper", help="One paper-trading decision cycle")
    p_paper.add_argument("--state", default=None)
    p_paper.set_defaults(func=cmd_paper)

    p_prev = sub.add_parser("preview", help="Preview synthetic spread for a symbol")
    p_prev.add_argument("symbol")
    p_prev.set_defaults(func=cmd_preview)

    p_serve = sub.add_parser("serve", help="Start always-on web monitor + paper loop")
    p_serve.add_argument("--host", default=None)
    p_serve.add_argument("--port", type=int, default=None)
    p_serve.add_argument("--reload", action="store_true")
    p_serve.set_defaults(func=cmd_serve)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()