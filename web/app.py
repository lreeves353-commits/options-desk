"""Always-on paper options monitor: FastAPI + background trading loop."""

from __future__ import annotations

import asyncio
import json
import threading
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
from starlette.middleware.base import BaseHTTPMiddleware

from src.audit import log_event, recent_events
from src.auth import (
    COOKIE_NAME,
    LOGS_ADMIN_EMAIL,
    authenticate,
    can_view_logs,
    client_ip,
    cookie_settings,
    create_session,
    create_user,
    destroy_session,
    session_user,
)
from src.backtest import (
    run_backtest,
    run_compare_backtests,
    run_compare_day_backtests,
    run_day_backtest,
)
from src.congress_trades import fetch_pelosi_trades, pelosi_tickers
from src.market_data import tradable_symbols
from src.day_trading import (
    DAY_STRATEGY_CHOICES,
    DAY_STRATEGY_IDS,
    DEFAULT_DAY_ENSEMBLE,
    DayConfig,
    normalize_day_modes,
)
from src.history import load_equity_history, load_json, seed_from_backtest_csv
from src.options_metrics import universe_dashboard
from src.paper import latest_market, run_day_paper_once, run_paper_once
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
METHOD_FILE = DATA_DIR / "selected_method.json"
UNIVERSE_FILE = DATA_DIR / "selected_universe.json"
DAY_STATE_FILE = DATA_DIR / "day_paper_state.json"
# Writable artifacts dir (Docker mounts ./output as :ro, so prefer data/)
ARTIFACTS_DIR = DATA_DIR / "artifacts"

# Named baskets the UI can one-click apply.
UNIVERSE_PRESETS: dict[str, list[str]] = {
    "theme": ["XLF", "JPM", "XLU", "CEG", "VST", "ITA", "LMT", "FCX", "CCJ", "AVGO"],
    "mega_tech": ["SPY", "QQQ", "IWM", "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "TSLA"],
    "indexes": ["SPY", "QQQ", "IWM", "DIA", "XLF", "XLE", "XLU", "XLK", "SMH", "URA"],
    "defense_power": ["ITA", "LMT", "RTX", "NOC", "XLU", "CEG", "VST", "CCJ", "FCX", "AVGO"],
    # Proven 2026-01-01..2026-12-01 with day_swing_momentum (~+103%).
    "rocket": ["NVDA", "TSLA", "SMH", "AVGO", "META", "AMD", "PLTR", "MU", "ARM", "QQQ"],
    "pelosi": ["NVDA", "AAPL", "GOOGL", "AMZN", "MSFT", "INTC", "UBER", "BE", "DIS"],
}

PELOSI_MODES = frozenset({"day_pelosi", "pelosi"})

runtime: dict[str, Any] = {
    "started_at": None,
    "last_cycle_at": None,
    "last_error": None,
    "cycles": 0,
    "running": False,
    "next_cycle_at": None,
    "backtest_busy": False,
}
_cycle_lock = threading.Lock()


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
    symbols: list[str] | None = Field(
        default=None,
        description="optional ticker list override for this simulation",
    )
    method: str | None = Field(
        default=None,
        description="trading method: options | day",
    )
    compare: bool = Field(
        default=False,
        description="If true, simulate each selected strategy independently and rank them",
    )
    seed_chart: bool = Field(
        default=True,
        description="Replace the monitor equity chart with this simulation",
    )


class UniverseRequest(BaseModel):
    symbols: list[str] = Field(default_factory=list, description="tickers to trade")
    preset: str | None = Field(
        default=None,
        description="optional named basket: theme | mega_tech | indexes | defense_power",
    )


class MethodRequest(BaseModel):
    method: str = Field(description="options | day")
    strategies: list[str] | None = Field(
        default=None,
        description="optional strategy ids for the chosen method",
    )


class AuthRequest(BaseModel):
    email: str = Field(min_length=5, max_length=120)
    password: str = Field(min_length=8, max_length=128)


def current_user(request: Request) -> dict[str, Any] | None:
    return session_user(request.cookies.get(COOKIE_NAME))


def require_user(request: Request) -> dict[str, Any] | JSONResponse:
    user = current_user(request)
    if user:
        return user
    return JSONResponse(
        {"ok": False, "error": "Login required", "auth_required": True},
        status_code=401,
    )


def require_logs_admin(request: Request) -> dict[str, Any] | JSONResponse:
    """Activity logs (with IPs) are restricted to LOGS_ADMIN_EMAIL only."""
    user = current_user(request)
    if not user:
        return JSONResponse(
            {"ok": False, "error": "Login required", "auth_required": True},
            status_code=401,
        )
    if not can_view_logs(user.get("email")):
        log_event(
            action="logs_denied",
            ip=client_ip(request),
            email=user.get("email"),
            path="/api/logs",
            method="GET",
            status=403,
        )
        return JSONResponse(
            {"ok": False, "error": "Logs are restricted to the admin account"},
            status_code=403,
        )
    return user


def _secure_cookie(request: Request) -> bool:
    # Render terminates TLS; honor forwarded proto so cookies stay Secure in prod.
    proto = (request.headers.get("x-forwarded-proto") or request.url.scheme or "").lower()
    return proto == "https"


def load_config() -> dict:
    with CONFIG_PATH.open() as f:
        return yaml.safe_load(f)


def normalize_symbols(symbols: list[str] | tuple[str, ...] | None) -> list[str]:
    """Uppercase ticker symbols, drop junk, keep order, cap size."""
    if not symbols:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for raw in symbols:
        sym = "".join(ch for ch in str(raw).strip().upper() if ch.isalnum() or ch in {".", "-", "^"})
        if len(sym) < 1 or len(sym) > 12 or sym in seen:
            continue
        seen.add(sym)
        out.append(sym)
        if len(out) >= 30:
            break
    return out


def pelosi_book() -> list[str]:
    live = normalize_symbols(pelosi_tickers())
    priced = tradable_symbols(live) if live else []
    book = normalize_symbols(priced or live)
    return book or list(UNIVERSE_PRESETS["pelosi"])


def selected_universe(cfg: dict | None = None) -> list[str]:
    cfg = cfg or load_config()
    saved = load_json(UNIVERSE_FILE, default={}) or {}
    symbols = normalize_symbols(saved.get("symbols") or [])
    if symbols:
        return symbols
    return normalize_symbols(cfg.get("universe") or []) or list(UNIVERSE_PRESETS["theme"])


def book_for_modes(
    cfg: dict | None = None,
    modes: list[str] | None = None,
    requested: list[str] | None = None,
    exclusive_pelosi: bool | None = None,
) -> list[str]:
    """Use her disclosed stocks when a Pelosi copy-trade model is active."""
    cfg = cfg or load_config()
    modes = list(modes or selected_strategies(cfg))
    tickers = normalize_symbols(requested) if requested else selected_universe(cfg)
    pelosi_on = bool(modes) and any(m in PELOSI_MODES for m in modes)
    if exclusive_pelosi is None:
        exclusive_pelosi = pelosi_on
    if exclusive_pelosi and pelosi_on:
        return pelosi_book() or tickers
    if pelosi_on:
        return normalize_symbols(list(tickers) + pelosi_book())
    return tickers


def apply_mode_universe(
    modes: list[str], method: str, force_day_rocket: bool = False
) -> list[str]:
    if modes and any(m in PELOSI_MODES for m in modes):
        return save_selected_universe(pelosi_book())
    if force_day_rocket and normalize_method(method) == "day":
        return save_selected_universe(UNIVERSE_PRESETS["rocket"])
    return selected_universe()


def save_selected_universe(symbols: list[str]) -> list[str]:
    symbols = normalize_symbols(symbols)
    if len(symbols) < 2:
        raise ValueError("Select at least 2 tickers")
    UNIVERSE_FILE.parent.mkdir(parents=True, exist_ok=True)
    UNIVERSE_FILE.write_text(json.dumps({"symbols": symbols}, indent=2))
    return symbols


def normalize_method(raw: str | None) -> str:
    name = str(raw or "options").strip().lower()
    if name in {"day", "day_trading", "daytrading", "equity", "auto_day"}:
        return "day"
    return "options"


def selected_method(cfg: dict | None = None) -> str:
    cfg = cfg or load_config()
    saved = load_json(METHOD_FILE, default={}) or {}
    if saved.get("method"):
        return normalize_method(saved.get("method"))
    strat_saved = load_json(STRATEGY_FILE, default={}) or {}
    if strat_saved.get("method"):
        return normalize_method(strat_saved.get("method"))
    return normalize_method(cfg.get("trading_method") or "options")


def save_selected_method(method: str) -> str:
    method = normalize_method(method)
    METHOD_FILE.parent.mkdir(parents=True, exist_ok=True)
    METHOD_FILE.write_text(json.dumps({"method": method}, indent=2))
    return method


def strategy_choices_for(method: str) -> list[tuple[str, str]]:
    if normalize_method(method) == "day":
        return list(DAY_STRATEGY_CHOICES)
    return list(STRATEGY_CHOICES)


_LEGACY_OPTIONS_DEFAULT = frozenset(
    {
        "quant_scan",
        "iv_premium",
        "probability",
        "bear_market",
        "trend",
        "momentum",
    }
)
_LEGACY_DAY_DEFAULT = frozenset(
    {
        "day_vwap",
        "day_orb",
        "day_momentum",
        "day_trend",
        "day_mean_reversion",
        "day_order_flow",
    }
)


def selected_strategies(cfg: dict | None = None, method: str | None = None) -> list[str]:
    cfg = cfg or load_config()
    method = normalize_method(method or selected_method(cfg))
    saved = load_json(STRATEGY_FILE, default={}) or {}

    if method == "day":
        modes = normalize_day_modes(saved.get("day_strategies") or [])
        if not modes and normalize_method(saved.get("method")) == "day":
            modes = normalize_day_modes(saved.get("strategies") or [])
        # Migrate prior broad/losing day baskets to the proven swing set.
        if modes and (
            set(modes) == _LEGACY_DAY_DEFAULT
            or (
                "day_swing_momentum" not in modes
                and set(modes) >= {"day_momentum", "day_trend", "day_mean_reversion"}
            )
        ):
            modes = []
        if modes:
            return modes
        day_cfg = cfg.get("day_trading") or {}
        cfg_modes = normalize_day_modes(day_cfg.get("ensemble_modes") or [])
        name = str(day_cfg.get("name") or "day_swing_momentum").lower()
        if name == "ensemble" or len(cfg_modes) > 1:
            return cfg_modes or list(DEFAULT_DAY_ENSEMBLE)
        if cfg_modes:
            return cfg_modes
        if name in DAY_STRATEGY_IDS:
            return [name]
        return list(DEFAULT_DAY_ENSEMBLE)

    modes = normalize_modes(saved.get("strategies") or [])
    # Migrate prior broad/losing options baskets to the MIDAS winner desk.
    if modes and (
        set(modes) == _LEGACY_OPTIONS_DEFAULT
        or (
            {"iv_premium", "probability", "quant_scan"} <= set(modes)
            and "midas" not in modes
            and "midas_aggressive" not in modes
        )
    ):
        modes = []
    if modes and not all(m.startswith("day_") for m in modes):
        return modes
    cfg_modes = normalize_modes(cfg.get("strategy", {}).get("ensemble_modes") or [])
    name = saved.get("strategy") or cfg.get("strategy", {}).get("name") or "midas"
    name = str(name).lower()
    if name == "ensemble" or len(cfg_modes) > 1:
        return cfg_modes or list(DEFAULT_ENSEMBLE)
    if cfg_modes:
        return cfg_modes
    if name in STRATEGY_IDS:
        return [name]
    return list(DEFAULT_ENSEMBLE)


def selected_strategy_name(cfg: dict | None = None, method: str | None = None) -> str:
    modes = selected_strategies(cfg, method=method)
    if len(modes) > 1:
        return "ensemble"
    return modes[0] if modes else ("day_momentum" if normalize_method(method or selected_method(cfg)) == "day" else "quant_scan")


def save_selected_strategies(modes: list[str], method: str | None = None) -> None:
    method = normalize_method(method or selected_method())
    if method == "day":
        modes = normalize_day_modes(modes)
        if not modes:
            raise ValueError("Select at least one day-trading strategy")
    else:
        modes = normalize_modes(modes)
        if not modes:
            raise ValueError("Select at least one options strategy")
    STRATEGY_FILE.parent.mkdir(parents=True, exist_ok=True)
    prior = load_json(STRATEGY_FILE, default={}) or {}
    payload = {
        **prior,
        "method": method,
        "strategy": "ensemble" if len(modes) > 1 else modes[0],
        "strategies": modes if method == "options" else list(prior.get("strategies") or []),
        "day_strategies": modes if method == "day" else list(prior.get("day_strategies") or []),
    }
    STRATEGY_FILE.write_text(json.dumps(payload, indent=2))
    save_selected_method(method)


def save_selected_strategy(name: str, method: str | None = None) -> None:
    method = normalize_method(method or selected_method())
    name = str(name).lower()
    if name == "ensemble":
        save_selected_strategies(
            list(DEFAULT_DAY_ENSEMBLE if method == "day" else DEFAULT_ENSEMBLE),
            method=method,
        )
        return
    ids = DAY_STRATEGY_IDS if method == "day" else STRATEGY_IDS
    if name not in ids:
        raise ValueError(f"Unknown strategy: {name}")
    save_selected_strategies([name], method=method)


def paper_state_path(cfg: dict, method: str | None = None) -> Path:
    method = normalize_method(method or selected_method(cfg))
    if method == "day":
        return DAY_STATE_FILE
    return ROOT / cfg["paper"]["state_file"]


def day_config_from_config(
    cfg: dict,
    override: str | None = None,
    overrides: list[str] | None = None,
) -> DayConfig:
    s = cfg.get("day_trading") or {}
    opt = cfg.get("strategy") or {}
    modes = normalize_day_modes(overrides or [])
    if not modes and override:
        if str(override).lower() == "ensemble":
            modes = normalize_day_modes(s.get("ensemble_modes") or list(DEFAULT_DAY_ENSEMBLE))
        else:
            modes = normalize_day_modes([override])
    if not modes:
        modes = selected_strategies(cfg, method="day")
    name = "ensemble" if len(modes) > 1 else modes[0]
    pelosi_only = bool(modes) and all(m == "day_pelosi" for m in modes)
    cfg_out = DayConfig(
        name=name,
        ensemble_modes=modes if len(modes) > 1 else [],
        lookback_days=int(s.get("lookback_days", 5)),
        momentum_threshold=float(s.get("momentum_threshold", 0.015)),
        midas_lookback=int(s.get("midas_lookback", 20)),
        midas_touch_pct=float(s.get("midas_touch_pct", opt.get("midas_touch_pct", 0.015))),
        ma_fast=int(s.get("ma_fast", 9)),
        ma_mid=int(s.get("ma_mid", 20)),
        ma_slow=int(s.get("ma_slow", 50)),
        rsi_period=int(s.get("rsi_period", 5)),
        rsi_oversold=float(s.get("rsi_oversold", 30)),
        rsi_overbought=float(s.get("rsi_overbought", 70)),
        bb_period=int(s.get("bb_period", 10)),
        bb_std=float(s.get("bb_std", 2.0)),
        pairs_lookback=int(s.get("pairs_lookback", 5)),
        pairs_min_spread=float(s.get("pairs_min_spread", 0.02)),
        vol_short=int(s.get("vol_short", 5)),
        vol_long=int(s.get("vol_long", 20)),
        vol_ratio_threshold=float(s.get("vol_ratio_threshold", 1.3)),
        quant_lookback=int(s.get("quant_lookback", 10)),
        quant_top_frac=float(s.get("quant_top_frac", 0.3)),
        breakout_lookback=int(s.get("breakout_lookback", 10)),
        vwap_lookback=int(s.get("vwap_lookback", 20)),
        vwap_touch_pct=float(s.get("vwap_touch_pct", 0.008)),
        orb_volume_mult=float(s.get("orb_volume_mult", 1.8)),
        flow_volume_mult=float(s.get("flow_volume_mult", 1.5)),
        flow_range_frac=float(s.get("flow_range_frac", 0.2)),
        max_positions=5 if pelosi_only else int(s.get("max_positions", 3)),
        long_only=bool(s.get("long_only", True)),
        risk_per_trade_pct=float(s.get("risk_per_trade_pct", 0.03)),
        max_portfolio_risk_pct=(
            0.15 if pelosi_only else float(s.get("max_portfolio_risk_pct", 0.09))
        ),
        take_profit_pct=9.0 if pelosi_only else float(s.get("take_profit_pct", 0.08)),
        stop_loss_pct=0.12 if pelosi_only else float(s.get("stop_loss_pct", 0.04)),
        daily_loss_limit_pct=float(s.get("daily_loss_limit_pct", 0.05)),
        max_hold_days=400 if pelosi_only else int(s.get("max_hold_days", 8)),
        slippage_pct=float(s.get("slippage_pct", 0.001)),
    )
    return cfg_out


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
    aggressive = len(modes) == 1 and modes[0] == "midas_aggressive"
    pelosi_only = bool(modes) and all(m == "pelosi" for m in modes)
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
        dte_target=max(int(s["dte_target"]), 60) if pelosi_only else s["dte_target"],
        long_delta=s["long_delta"],
        short_delta=s["short_delta"],
        max_positions=5 if pelosi_only else s["max_positions"],
        risk_per_trade_pct=(
            max(float(s["risk_per_trade_pct"]), 0.10) if aggressive else s["risk_per_trade_pct"]
        ),
        max_portfolio_risk_pct=(
            max(float(s["max_portfolio_risk_pct"]), 0.30)
            if aggressive
            else s["max_portfolio_risk_pct"]
        ),
        take_profit_pct=s["take_profit_pct"],
        stop_loss_pct=s["stop_loss_pct"],
        min_dte_to_hold=s["min_dte_to_hold"],
        iv_annual=s["iv_annual"],
        use_dynamic_iv=bool(s.get("use_dynamic_iv", True)),
        bid_ask_spread_pct=s["bid_ask_spread_pct"],
        risk_free_rate=cfg.get("risk_free_rate", 0.045),
    )


def run_cycle() -> dict:
    with _cycle_lock:
        return _run_cycle_locked()


def _run_cycle_locked() -> dict:
    cfg = load_config()
    paper = cfg["paper"]
    method = selected_method(cfg)
    state_path = paper_state_path(cfg, method)
    try:
        if method == "day":
            snap = run_day_paper_once(
                symbols=book_for_modes(cfg, selected_strategies(cfg, method="day")),
                starting_capital=float(cfg["starting_capital"]),
                day_cfg=day_config_from_config(cfg),
                state_file=str(state_path),
                equity_history_file=str(
                    ROOT / paper.get("equity_history_file", "data/equity_history.jsonl")
                ),
            )
        else:
            snap = run_paper_once(
                symbols=book_for_modes(cfg, selected_strategies(cfg, method="options")),
                starting_capital=float(cfg["starting_capital"]),
                strategy_cfg=strategy_from_config(cfg),
                state_file=str(state_path),
                equity_history_file=str(
                    ROOT / paper.get("equity_history_file", "data/equity_history.jsonl")
                ),
            )
        runtime["last_cycle_at"] = datetime.now(timezone.utc).isoformat()
        runtime["last_error"] = None
        runtime["cycles"] += 1
        return snap
    except Exception as exc:  # noqa: BLE001 — surface to monitor
        runtime["last_error"] = str(exc)
        runtime["last_cycle_at"] = datetime.now(timezone.utc).isoformat()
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
    # Seed the proven 2026 rocket day desk only when nothing is saved yet.
    # Overwriting on every boot was deselecting Nancy Pelosi copy after restarts.
    try:
        saved = load_json(STRATEGY_FILE, default={}) or {}
        has_saved = bool(saved.get("day_strategies") or saved.get("strategies") or saved.get("method"))
        if not has_saved:
            save_selected_method("day")
            save_selected_strategies(list(DEFAULT_DAY_ENSEMBLE), method="day")
            save_selected_universe(UNIVERSE_PRESETS["rocket"])
    except Exception:
        pass
    try:
        fetch_pelosi_trades()
    except Exception:
        pass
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


class AccessLogMiddleware(BaseHTTPMiddleware):
    """Log API hits with client IP + logged-in username."""

    async def dispatch(self, request: Request, call_next):
        path = request.url.path
        if not path.startswith("/api/"):
            return await call_next(request)
        # Health checks stay quiet.
        if path in {"/api/health"}:
            return await call_next(request)
        response = await call_next(request)
        try:
            user = current_user(request)
            log_event(
                action="http",
                ip=client_ip(request),
                email=(user or {}).get("email"),
                path=path,
                method=request.method,
                status=response.status_code,
            )
        except Exception:
            pass
        return response


app.add_middleware(AccessLogMiddleware)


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


@app.post("/api/auth/register")
async def api_auth_register(body: AuthRequest, request: Request):
    ip = client_ip(request)
    try:
        user = create_user(body.email, body.password)
    except ValueError as exc:
        log_event(
            action="register_failed",
            ip=ip,
            detail={"email": body.email, "error": str(exc)},
        )
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
    token = create_session(user["email"], ip=ip)
    log_event(
        action="register",
        ip=ip,
        email=user["email"],
        detail={"email": user["email"]},
    )
    resp = JSONResponse(
        {
            "ok": True,
            "user": {
                **user,
                "can_view_logs": can_view_logs(user["email"]),
            },
        }
    )
    resp.set_cookie(value=token, **cookie_settings(secure=_secure_cookie(request)))
    return resp


@app.post("/api/auth/login")
async def api_auth_login(body: AuthRequest, request: Request):
    ip = client_ip(request)
    user = authenticate(body.email, body.password)
    if not user:
        log_event(
            action="login_failed",
            ip=ip,
            detail={"email": body.email},
        )
        return JSONResponse(
            {"ok": False, "error": "Invalid email or password"},
            status_code=401,
        )
    token = create_session(user["email"], ip=ip)
    log_event(action="login", ip=ip, email=user["email"])
    resp = JSONResponse(
        {
            "ok": True,
            "user": {
                **user,
                "can_view_logs": can_view_logs(user["email"]),
            },
        }
    )
    resp.set_cookie(value=token, **cookie_settings(secure=_secure_cookie(request)))
    return resp


@app.post("/api/auth/logout")
async def api_auth_logout(request: Request):
    ip = client_ip(request)
    user = current_user(request)
    destroy_session(request.cookies.get(COOKIE_NAME))
    log_event(
        action="logout",
        ip=ip,
        email=(user or {}).get("email"),
    )
    resp = JSONResponse({"ok": True})
    resp.delete_cookie(COOKIE_NAME, path="/")
    return resp


@app.get("/api/auth/me")
async def api_auth_me(request: Request):
    user = current_user(request)
    if not user:
        return JSONResponse({"ok": True, "authenticated": False, "user": None})
    return JSONResponse(
        {
            "ok": True,
            "authenticated": True,
            "user": {
                "email": user["email"],
                "ip": client_ip(request),
                "can_view_logs": can_view_logs(user.get("email")),
            },
        }
    )


@app.get("/api/logs")
async def api_logs(request: Request, limit: int = 100):
    """IP/activity logs — admin email only (lreeves353@hotmail.com)."""
    auth = require_logs_admin(request)
    if isinstance(auth, JSONResponse):
        return auth
    rows = recent_events(limit=limit)
    log_event(
        action="logs_view",
        ip=client_ip(request),
        email=auth["email"],
        path="/api/logs",
        method="GET",
        status=200,
        detail={"count": len(rows)},
    )
    return JSONResponse(
        {
            "ok": True,
            "ip": client_ip(request),
            "email": auth["email"],
            "admin": LOGS_ADMIN_EMAIL,
            "events": rows,
        }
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
    method = selected_method(cfg)
    state = load_json(paper_state_path(cfg, method), default={}) or {}
    metrics = load_json(ARTIFACTS_DIR / "metrics.json", default=None) or load_json(
        ROOT / "output" / "metrics.json", default={}
    ) or {}
    history = load_equity_history(ROOT / paper.get("equity_history_file", "data/equity_history.jsonl"))
    choices = strategy_choices_for(method)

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
                "method": method,
                "name": selected_strategy_name(cfg, method=method),
                "strategies": selected_strategies(cfg, method=method),
                "strategy_choices": [{"id": k, "label": v} for k, v in choices],
                "options_choices": [{"id": k, "label": v} for k, v in STRATEGY_CHOICES],
                "day_choices": [{"id": k, "label": v} for k, v in DAY_STRATEGY_CHOICES],
                "universe": book_for_modes(cfg, selected_strategies(cfg, method=method)),
                "universe_presets": [
                    {
                        "id": key,
                        "label": {
                            "theme": "Theme",
                            "mega_tech": "Mega Tech",
                            "indexes": "Indexes",
                            "defense_power": "Defense Power",
                            "rocket": "Rocket (+103%)",
                            "pelosi": "Pelosi filings",
                        }.get(key, key.replace("_", " ").title()),
                        "symbols": pelosi_book() if key == "pelosi" else syms,
                    }
                    for key, syms in UNIVERSE_PRESETS.items()
                ],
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
    panel, *_ = latest_market(
        book_for_modes(cfg, selected_strategies(cfg)),
        max(strat.min_history_bars(), 280),
    )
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


@app.get("/api/universe")
async def api_universe_get():
    cfg = load_config()
    return JSONResponse(
        {
            "ok": True,
            "symbols": selected_universe(cfg),
            "presets": [
                {"id": key, "label": key.replace("_", " ").title(), "symbols": syms}
                for key, syms in UNIVERSE_PRESETS.items()
            ],
        }
    )


@app.post("/api/universe")
async def api_universe_set(body: UniverseRequest):
    try:
        if body.preset:
            key = str(body.preset).strip().lower()
            if key not in UNIVERSE_PRESETS:
                return JSONResponse(
                    {"ok": False, "error": f"Unknown preset: {body.preset}"},
                    status_code=400,
                )
            symbols = save_selected_universe(
                pelosi_book() if key == "pelosi" else UNIVERSE_PRESETS[key]
            )
        else:
            symbols = save_selected_universe(body.symbols)
        return JSONResponse({"ok": True, "symbols": symbols})
    except ValueError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)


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
    symbols: list[str] | None = None,
    method: str | None = None,
) -> dict[str, Any]:
    cfg = load_config()
    method = normalize_method(method or selected_method(cfg))
    bt_cfg = cfg.get("backtest", {})
    start_s = start or bt_cfg.get("start", "2023-01-01")
    end_s = end or bt_cfg.get("end", "2025-12-01")
    if method == "day":
        modes = normalize_day_modes(strategies or [])
        if not modes:
            modes = [k for k, _ in DAY_STRATEGY_CHOICES]
        base_cfg = day_config_from_config(cfg, overrides=[modes[0]])
        compare_fn = run_compare_day_backtests
    else:
        modes = normalize_modes(strategies or [])
        if not modes:
            modes = [k for k, _ in STRATEGY_CHOICES]
        base_cfg = strategy_from_config(cfg, overrides=[modes[0]])
        compare_fn = run_compare_backtests
    tickers = book_for_modes(
        cfg,
        modes,
        requested=normalize_symbols(symbols) if symbols else None,
        exclusive_pelosi=bool(modes) and all(m in PELOSI_MODES for m in modes),
    )
    if len(tickers) < 2:
        raise ValueError("Select at least 2 tickers")
    comparisons = compare_fn(
        symbols=tickers,
        start=start_s,
        end=end_s,
        starting_capital=float(cfg["starting_capital"]),
        base_cfg=base_cfg,
        strategy_ids=modes,
        rebalance_every_n_days=int(bt_cfg.get("rebalance_every_n_days", 1)),
    )
    winner = comparisons[0] if comparisons else None
    if winner:
        save_selected_strategies([winner["id"]], method=method)
        apply_mode_universe([winner["id"]], method, force_day_rocket=False)

    out_dir = ARTIFACTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "mode": "compare",
        "method": method,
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
        "method": method,
        "ran_at": datetime.now(timezone.utc).isoformat(),
        "start": start_s,
        "end": end_s,
        "strategy": "compare",
        "strategies": modes,
        "universe": tickers,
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
    symbols: list[str] | None = None,
    method: str | None = None,
) -> dict[str, Any]:
    cfg = load_config()
    method = normalize_method(method or selected_method(cfg))
    if compare:
        return _run_compare_job(
            start,
            end,
            seed_chart,
            strategies=strategies,
            symbols=symbols,
            method=method,
        )

    bt_cfg = cfg.get("backtest", {})
    start_s = start or bt_cfg.get("start", "2023-01-01")
    end_s = end or bt_cfg.get("end", "2025-12-01")
    if method == "day":
        modes = normalize_day_modes(strategies or [])
        if not modes and strategy:
            if str(strategy).lower() == "ensemble":
                modes = list(DEFAULT_DAY_ENSEMBLE)
            else:
                modes = normalize_day_modes([strategy])
        if modes:
            save_selected_strategies(modes, method="day")
        day_cfg = day_config_from_config(cfg, overrides=modes or None, override=strategy)
        active = day_cfg.active_modes()
        tickers = book_for_modes(
            cfg,
            modes or None,
            requested=normalize_symbols(symbols) if symbols else None,
            exclusive_pelosi=bool(modes) and any(m in PELOSI_MODES for m in modes),
        )
        if len(tickers) < 2:
            raise ValueError("Select at least 2 tickers")
        if modes and any(m in PELOSI_MODES for m in modes):
            save_selected_universe(tickers)
        elif symbols:
            save_selected_universe(tickers)
        elif modes:
            apply_mode_universe(modes, "day")
        result = run_day_backtest(
            symbols=tickers,
            start=start_s,
            end=end_s,
            starting_capital=float(cfg["starting_capital"]),
            day_cfg=day_cfg,
            rebalance_every_n_days=int(bt_cfg.get("rebalance_every_n_days", 1)),
        )
        strat_name = day_cfg.name
    else:
        modes = normalize_modes(strategies or [])
        if not modes and strategy:
            if str(strategy).lower() == "ensemble":
                modes = list(DEFAULT_ENSEMBLE)
            else:
                modes = normalize_modes([strategy])
        if modes:
            save_selected_strategies(modes, method="options")
        tickers = book_for_modes(
            cfg,
            modes or None,
            requested=normalize_symbols(symbols) if symbols else None,
            exclusive_pelosi=bool(modes) and any(m in PELOSI_MODES for m in modes),
        )
        if len(tickers) < 2:
            raise ValueError("Select at least 2 tickers")
        if modes and any(m in PELOSI_MODES for m in modes):
            save_selected_universe(tickers)
        elif symbols:
            save_selected_universe(tickers)
        elif modes:
            apply_mode_universe(modes, "options")
        strat_cfg = strategy_from_config(cfg, overrides=modes or None, override=strategy)
        active = strat_cfg.active_modes()
        result = run_backtest(
            symbols=tickers,
            start=start_s,
            end=end_s,
            starting_capital=float(cfg["starting_capital"]),
            strategy_cfg=strat_cfg,
            rebalance_every_n_days=int(bt_cfg.get("rebalance_every_n_days", 1)),
        )
        strat_name = strat_cfg.name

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
        "mode": "ensemble" if len(active) > 1 else "single",
        "method": method,
        "ran_at": datetime.now(timezone.utc).isoformat(),
        "start": start_s,
        "end": end_s,
        "strategy": strat_name,
        "strategies": active,
        "universe": tickers,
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


@app.get("/api/pelosi")
async def api_pelosi():
    """Public STOCK Act disclosures used by the Pelosi copy-trade models."""
    try:
        payload = await asyncio.to_thread(fetch_pelosi_trades)
        trades = list(payload.get("trades") or [])
        return JSONResponse(
            {
                "ok": bool(trades),
                "member": payload.get("member"),
                "bioguide": payload.get("bioguide"),
                "sources": payload.get("sources"),
                "fetched_at": payload.get("fetched_at"),
                "stale": bool(payload.get("stale")),
                "errors": payload.get("errors") or [],
                "count": len(trades),
                "tickers": pelosi_book() or payload.get("tickers") or [],
                "trades": trades[:40],
                "note": (
                    "Copy on disclosure/filing date, not the trade date. "
                    "STOCK Act filings can lag 30–45 days. Amounts are ranges. "
                    "Spouse/joint activity is included. Official source: House Clerk PTRs."
                ),
            }
        )
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": str(exc), "trades": []}, status_code=500)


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


@app.post("/api/method")
async def api_method_set(body: MethodRequest):
    try:
        prior_method = selected_method()
        prior_modes = selected_strategies(method=prior_method)
        method = save_selected_method(body.method)
        if body.strategies is not None:
            modes = body.strategies
        else:
            # Restore the last saved models for this method so switching
            # Options ↔ Day does not wipe Nancy Pelosi copy.
            modes = selected_strategies(method=method)
        save_selected_strategies(modes, method=method)
        active = selected_strategies(method=method)
        symbols = apply_mode_universe(active, method, force_day_rocket=method == "day")
        cycle_error = None
        snapshot = None
        if method != prior_method or active != prior_modes:
            try:
                snapshot = await asyncio.to_thread(run_cycle)
            except Exception as exc:  # noqa: BLE001
                cycle_error = str(exc)
        return JSONResponse(
            {
                "ok": True,
                "method": method,
                "strategies": selected_strategies(method=method),
                "strategy_choices": [
                    {"id": k, "label": v} for k, v in strategy_choices_for(method)
                ],
                "symbols": symbols,
                "cycle_error": cycle_error,
                "open_positions": (snapshot or {}).get("open_positions") or [],
            }
        )
    except ValueError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)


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
            body.symbols,
            body.method,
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
