"""Always-on paper options monitor: FastAPI + background trading loop."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from src.backtest import run_backtest, run_compare_backtests
from src.history import load_equity_history, load_json, seed_from_backtest_csv
from src.options_metrics import universe_dashboard
from src.paper import latest_market, run_paper_once
from src.strategy import (
    DEFAULT_ENSEMBLE,
    STRATEGY_CHOICES,
    STRATEGY_IDS,
    StrategyConfig,
    normalize_modes,
)

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.yaml"
WEB_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
BACKTEST_CACHE = DATA_DIR / "last_backtest.json"
STRATEGY_FILE = DATA_DIR / "selected_strategy.json"
# Writable artifacts dir (Docker mounts ./output as :ro, so prefer data/)
ARTIFACTS_DIR = DATA_DIR / "artifacts"

runtime: dict[str, Any] = {
    "started_at": None,
    "last_cycle_at": None,
    "last_error": None,
    "cycles": 0,
    "running": False,
    "next_cycle_at": None,
    "backtest_busy": False,
}


class BacktestRequest(BaseModel):
    start: str | None = Field(default=None, description="YYYY-MM-DD")
    end: str | None = Field(default=None, description="YYYY-MM-DD")
    strategy: str | None = Field(
        default=None,
        description="single strategy id (legacy)",
    )
    strategies: list[str] | None = Field(
        default=None,
        description="one or more strategy ids to run together (ensemble) or compare",
    )
    compare: bool = Field(
        default=False,
        description="If true, simulate each selected strategy independently and rank them",
    )
    seed_chart: bool = Field(
        default=True,
        description="Replace the monitor equity chart with this simulation",
    )


def load_config() -> dict:
    with CONFIG_PATH.open() as f:
        return yaml.safe_load(f)


def selected_strategies(cfg: dict | None = None) -> list[str]:
    cfg = cfg or load_config()
    saved = load_json(STRATEGY_FILE, default={}) or {}
    modes = normalize_modes(saved.get("strategies") or [])
    if modes:
        return modes
    cfg_modes = normalize_modes(cfg.get("strategy", {}).get("ensemble_modes") or [])
    name = saved.get("strategy") or cfg.get("strategy", {}).get("name") or "quant_scan"
    name = str(name).lower()
    if name == "ensemble" or len(cfg_modes) > 1:
        return cfg_modes or list(DEFAULT_ENSEMBLE)
    if cfg_modes:
        return cfg_modes
    if name in STRATEGY_IDS:
        return [name]
    return ["quant_scan"]


def selected_strategy_name(cfg: dict | None = None) -> str:
    modes = selected_strategies(cfg)
    if len(modes) > 1:
        return "ensemble"
    return modes[0] if modes else "quant_scan"


def save_selected_strategies(modes: list[str]) -> None:
    modes = normalize_modes(modes)
    if not modes:
        raise ValueError("Select at least one strategy")
    STRATEGY_FILE.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "strategy": "ensemble" if len(modes) > 1 else modes[0],
        "strategies": modes,
    }
    STRATEGY_FILE.write_text(json.dumps(payload, indent=2))


def save_selected_strategy(name: str) -> None:
    name = str(name).lower()
    if name == "ensemble":
        save_selected_strategies(list(DEFAULT_ENSEMBLE))
        return
    if name not in STRATEGY_IDS:
        raise ValueError(f"Unknown strategy: {name}")
    save_selected_strategies([name])


def strategy_from_config(
    cfg: dict,
    override: str | None = None,
    overrides: list[str] | None = None,
) -> StrategyConfig:
    s = cfg["strategy"]
    modes = normalize_modes(overrides or [])
    if not modes and override:
        if str(override).lower() == "ensemble":
            modes = normalize_modes(s.get("ensemble_modes") or list(DEFAULT_ENSEMBLE))
        else:
            modes = normalize_modes([override])
    if not modes:
        modes = selected_strategies(cfg)
    name = "ensemble" if len(modes) > 1 else modes[0]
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


def run_cycle() -> dict:
    cfg = load_config()
    paper = cfg["paper"]
    try:
        snap = run_paper_once(
            symbols=cfg["universe"],
            starting_capital=float(cfg["starting_capital"]),
            strategy_cfg=strategy_from_config(cfg),
            state_file=str(ROOT / paper["state_file"]),
            equity_history_file=str(ROOT / paper.get("equity_history_file", "data/equity_history.jsonl")),
        )
        runtime["last_cycle_at"] = datetime.now(timezone.utc).isoformat()
        runtime["last_error"] = None
        runtime["cycles"] += 1
        return snap
    except Exception as exc:  # noqa: BLE001 — surface to monitor
        runtime["last_error"] = str(exc)
        runtime["last_cycle_at"] = datetime.now(timezone.utc).isoformat()
        state_path = ROOT / paper["state_file"]
        state = load_json(state_path, default={}) or {}
        state["last_error"] = str(exc)
        state["status"] = "error"
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps(state, indent=2, default=str))
        raise


async def paper_loop(poll_seconds: int) -> None:
    runtime["running"] = True
    # First cycle shortly after boot so the dashboard has live data.
    await asyncio.sleep(2)
    while True:
        try:
            await asyncio.to_thread(run_cycle)
        except Exception:
            # Keep the service alive; error is recorded in runtime/state.
            pass
        runtime["next_cycle_at"] = (
            datetime.now(timezone.utc).timestamp() + poll_seconds
        )
        await asyncio.sleep(poll_seconds)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    cfg = load_config()
    seed_from_backtest_csv(
        ARTIFACTS_DIR / "equity_curve.csv",
        ROOT / cfg["paper"].get("equity_history_file", "data/equity_history.jsonl"),
    )
    # Fall back to bundled local output/ if present (dev machines).
    if not (ARTIFACTS_DIR / "equity_curve.csv").exists():
        seed_from_backtest_csv(
            ROOT / "output" / "equity_curve.csv",
            ROOT / cfg["paper"].get("equity_history_file", "data/equity_history.jsonl"),
        )
    runtime["started_at"] = datetime.now(timezone.utc).isoformat()
    poll = int(cfg["paper"].get("poll_seconds", 3600))
    task = asyncio.create_task(paper_loop(poll))
    try:
        yield
    finally:
        runtime["running"] = False
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


app = FastAPI(title="Options Desk", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(WEB_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(WEB_DIR / "templates"))


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    cfg = load_config()
    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "title": cfg.get("web", {}).get("title", "Options Desk"),
            "starting_capital": cfg["starting_capital"],
        },
    )


@app.get("/api/health")
async def api_health():
    """Cheap health/keep-alive endpoint for Render + external cron."""
    return JSONResponse(
        {
            "ok": True,
            "running": runtime["running"],
            "cycles": runtime["cycles"],
            "started_at": runtime["started_at"],
            "last_cycle_at": runtime["last_cycle_at"],
            "last_error": runtime["last_error"],
        }
    )


@app.get("/api/status")
async def api_status():
    cfg = load_config()
    paper = cfg["paper"]
    state = load_json(ROOT / paper["state_file"], default={}) or {}
    metrics = load_json(ARTIFACTS_DIR / "metrics.json", default=None) or load_json(
        ROOT / "output" / "metrics.json", default={}
    ) or {}
    history = load_equity_history(ROOT / paper.get("equity_history_file", "data/equity_history.jsonl"))

    starting = float(cfg["starting_capital"])
    equity = float(state.get("equity", starting))
    cash = float(state.get("cash", starting))
    open_pos = state.get("open_positions", [])
    closed = state.get("closed_positions", [])
    pnl = equity - starting
    pnl_pct = (pnl / starting) * 100.0 if starting else 0.0

    wins = [t for t in closed if float(t.get("pnl", 0) or 0) > 0]
    win_rate = (len(wins) / len(closed) * 100.0) if closed else None

    return JSONResponse(
        {
            "bot": {
                "name": selected_strategy_name(cfg),
                "strategies": selected_strategies(cfg),
                "strategy_choices": [{"id": k, "label": v} for k, v in STRATEGY_CHOICES],
                "universe": cfg["universe"],
                "poll_seconds": paper.get("poll_seconds", 3600),
                "started_at": runtime["started_at"],
                "last_cycle_at": runtime["last_cycle_at"],
                "next_cycle_at": runtime["next_cycle_at"],
                "cycles": runtime["cycles"],
                "running": runtime["running"],
                "last_error": runtime["last_error"] or state.get("last_error"),
            },
            "account": {
                "starting_capital": starting,
                "equity": equity,
                "cash": cash,
                "pnl": pnl,
                "pnl_pct": pnl_pct,
                "open_count": len(open_pos),
                "closed_count": len(closed),
                "win_rate_pct": win_rate,
                "asof": state.get("asof"),
                "updated_at": state.get("updated_at"),
            },
            "open_positions": open_pos,
            "closed_positions": list(reversed(closed[-40:])),
            "actions": state.get("actions", []),
            "backtest_metrics": metrics,
            "equity_history": history,
        }
    )


@app.post("/api/cycle")
async def api_cycle():
    """Manual trigger for an immediate paper cycle."""
    try:
        snap = await asyncio.to_thread(run_cycle)
        return JSONResponse({"ok": True, "snapshot": snap})
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)


def _fetch_universe_metrics() -> list[dict[str, Any]]:
    cfg = load_config()
    strat = strategy_from_config(cfg)
    panel, _ = latest_market(cfg["universe"], max(strat.min_history_bars(), 280))
    if panel.empty:
        return []
    return universe_dashboard(
        panel,
        panel.index[-1],
        dte=strat.dte_target,
        r=strat.risk_free_rate,
    )


@app.get("/api/metrics")
async def api_metrics():
    """Options desk scan: IV Rank, delta, theta, POP, expected move, MAs, RSI."""
    try:
        rows = await asyncio.to_thread(_fetch_universe_metrics)
        return JSONResponse({"ok": True, "rows": rows, "asof": datetime.now(timezone.utc).isoformat()})
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": str(exc), "rows": []}, status_code=500)


def _seed_equity_chart(cfg: dict, equity_points: list[dict[str, Any]]) -> None:
    hist_path = ROOT / cfg["paper"].get("equity_history_file", "data/equity_history.jsonl")
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    with hist_path.open("w") as out:
        for point in equity_points:
            out.write(
                json.dumps(
                    {
                        "ts": point["ts"],
                        "equity": point["equity"],
                        "cash": point["equity"],
                        "open_positions": 0,
                        "source": "backtest",
                    }
                )
                + "\n"
            )


def _run_compare_job(
    start: str | None,
    end: str | None,
    seed_chart: bool,
    strategies: list[str] | None = None,
) -> dict[str, Any]:
    cfg = load_config()
    bt_cfg = cfg.get("backtest", {})
    start_s = start or bt_cfg.get("start", "2023-01-01")
    end_s = end or bt_cfg.get("end", "2025-12-01")
    modes = normalize_modes(strategies or [])
    if not modes:
        modes = [k for k, _ in STRATEGY_CHOICES]
    base_cfg = strategy_from_config(cfg, overrides=[modes[0]])
    comparisons = run_compare_backtests(
        symbols=cfg["universe"],
        start=start_s,
        end=end_s,
        starting_capital=float(cfg["starting_capital"]),
        base_cfg=base_cfg,
        strategy_ids=modes,
        rebalance_every_n_days=int(bt_cfg.get("rebalance_every_n_days", 1)),
    )
    winner = comparisons[0] if comparisons else None
    if winner:
        save_selected_strategies([winner["id"]])

    out_dir = ARTIFACTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "mode": "compare",
        "start": start_s,
        "end": end_s,
        "winner": winner["id"] if winner else None,
        "rows": [
            {
                "id": row["id"],
                "label": row["label"],
                "metrics": row["metrics"],
            }
            for row in comparisons
        ],
    }
    (out_dir / "compare_metrics.json").write_text(json.dumps(summary, indent=2))
    if winner:
        (out_dir / "metrics.json").write_text(json.dumps(winner["metrics"], indent=2))

    payload = {
        "ok": True,
        "mode": "compare",
        "ran_at": datetime.now(timezone.utc).isoformat(),
        "start": start_s,
        "end": end_s,
        "strategy": "compare",
        "strategies": modes,
        "winner": winner["id"] if winner else None,
        "metrics": winner["metrics"] if winner else {},
        "comparisons": [
            {
                "id": row["id"],
                "label": row["label"],
                "metrics": row["metrics"],
            }
            for row in comparisons
        ],
        "equity_curve": winner["equity_curve"] if winner else [],
        "trades": [],
    }
    BACKTEST_CACHE.parent.mkdir(parents=True, exist_ok=True)
    BACKTEST_CACHE.write_text(json.dumps(payload, indent=2, default=str))

    if seed_chart and winner and winner.get("equity_curve"):
        _seed_equity_chart(cfg, winner["equity_curve"])

    return payload


def _run_backtest_job(
    start: str | None,
    end: str | None,
    seed_chart: bool,
    strategy: str | None = None,
    strategies: list[str] | None = None,
    compare: bool = False,
) -> dict[str, Any]:
    if compare:
        return _run_compare_job(start, end, seed_chart, strategies=strategies)

    cfg = load_config()
    bt_cfg = cfg.get("backtest", {})
    start_s = start or bt_cfg.get("start", "2023-01-01")
    end_s = end or bt_cfg.get("end", "2025-12-01")
    modes = normalize_modes(strategies or [])
    if not modes and strategy:
        if str(strategy).lower() == "ensemble":
            modes = list(DEFAULT_ENSEMBLE)
        else:
            modes = normalize_modes([strategy])
    if modes:
        save_selected_strategies(modes)
    strat_cfg = strategy_from_config(cfg, overrides=modes or None, override=strategy)
    result = run_backtest(
        symbols=cfg["universe"],
        start=start_s,
        end=end_s,
        starting_capital=float(cfg["starting_capital"]),
        strategy_cfg=strat_cfg,
        rebalance_every_n_days=int(bt_cfg.get("rebalance_every_n_days", 1)),
    )

    out_dir = ARTIFACTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    result.equity_curve.to_csv(out_dir / "equity_curve.csv", header=True)
    if not result.trades.empty:
        result.trades.to_csv(out_dir / "trades.csv", index=False)
    (out_dir / "metrics.json").write_text(json.dumps(result.metrics, indent=2))

    equity_points = [
        {
            "ts": ts.isoformat() if hasattr(ts, "isoformat") else str(ts),
            "equity": round(float(eq), 2),
        }
        for ts, eq in result.equity_curve.items()
    ]
    trades: list[dict[str, Any]] = []
    if not result.trades.empty:
        trades = json.loads(result.trades.tail(40).to_json(orient="records", date_format="iso"))

    payload = {
        "ok": True,
        "mode": "ensemble" if len(strat_cfg.active_modes()) > 1 else "single",
        "ran_at": datetime.now(timezone.utc).isoformat(),
        "start": start_s,
        "end": end_s,
        "strategy": strat_cfg.name,
        "strategies": strat_cfg.active_modes(),
        "metrics": result.metrics,
        "equity_curve": equity_points,
        "trades": trades,
        "comparisons": [],
    }
    BACKTEST_CACHE.parent.mkdir(parents=True, exist_ok=True)
    BACKTEST_CACHE.write_text(json.dumps(payload, indent=2, default=str))

    if seed_chart:
        _seed_equity_chart(cfg, equity_points)

    return payload


@app.get("/api/backtest")
async def api_backtest_get():
    cached = load_json(BACKTEST_CACHE, default=None)
    if not cached:
        metrics = load_json(ARTIFACTS_DIR / "metrics.json", default=None) or load_json(
            ROOT / "output" / "metrics.json", default=None
        )
        if not metrics:
            return JSONResponse({"ok": False, "error": "No simulation yet"}, status_code=404)
        return JSONResponse({"ok": True, "metrics": metrics, "equity_curve": [], "trades": []})
    return JSONResponse(cached)


@app.post("/api/backtest")
async def api_backtest_run(body: BacktestRequest):
    if runtime["backtest_busy"]:
        return JSONResponse(
            {"ok": False, "error": "A simulation is already running"},
            status_code=409,
        )
    runtime["backtest_busy"] = True
    try:
        payload = await asyncio.to_thread(
            _run_backtest_job,
            body.start,
            body.end,
            body.seed_chart,
            body.strategy,
            body.strategies,
            body.compare,
        )
        return JSONResponse(payload)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)
    finally:
        runtime["backtest_busy"] = False


def main() -> None:
    import uvicorn

    cfg = load_config()
    web = cfg.get("web", {})
    uvicorn.run(
        "web.app:app",
        host=web.get("host", "0.0.0.0"),
        port=int(web.get("port", 8080)),
        reload=False,
    )


if __name__ == "__main__":
    main()
