"""Historical underlying prices via yfinance, with a Yahoo chart fallback."""

from __future__ import annotations

import json
import ssl
import subprocess
import urllib.request
from datetime import datetime, timedelta, timezone
from functools import lru_cache

import numpy as np
import pandas as pd
import yfinance as yf

# Old disclosure tickers that still have a listed successor.
TICKER_ALIASES = {
    "FB": "META",
}

_UA = "options-desk/1.0 (paper desk price history)"
_tradable_cache: dict[tuple[str, ...], tuple[datetime, list[str]]] = {}
_TRADABLE_TTL = timedelta(hours=6)


def map_ticker(symbol: str) -> str:
    raw = str(symbol or "").strip().upper()
    return TICKER_ALIASES.get(raw, raw)


def _normalize_ohlcv(raw: pd.DataFrame, symbol: str) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame()
    out = raw.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [c[0] for c in out.columns]
    need = ["Open", "High", "Low", "Close", "Volume"]
    if any(col not in out.columns for col in need):
        return pd.DataFrame()
    out = out[need].copy()
    out.index = pd.to_datetime(out.index).tz_localize(None)
    out = out.dropna(subset=["Close"])
    if out.empty:
        return pd.DataFrame()
    out["symbol"] = symbol
    return out.sort_index()


def _http_get(url: str, timeout: int = 20) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": _UA, "Accept": "*/*"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except Exception:
        try:
            ctx = ssl._create_unverified_context()
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                return resp.read()
        except Exception:
            return subprocess.check_output(
                ["curl", "-fsSL", "-A", _UA, "--max-time", str(timeout), url],
                stderr=subprocess.STDOUT,
            )


def _from_yahoo_chart(symbol: str, start: str, end: str) -> pd.DataFrame:
    start_ts = int(pd.Timestamp(start).timestamp())
    end_ts = int((pd.Timestamp(end) + pd.Timedelta(days=1)).timestamp())
    url = (
        "https://query1.finance.yahoo.com/v8/finance/chart/"
        f"{symbol}?period1={start_ts}&period2={end_ts}&interval=1d&events=history"
    )
    try:
        payload = json.loads(_http_get(url).decode("utf-8"))
    except Exception:
        return pd.DataFrame()
    result = ((payload.get("chart") or {}).get("result") or [None])[0]
    if not result:
        return pd.DataFrame()
    stamps = result.get("timestamp") or []
    quote = ((result.get("indicators") or {}).get("quote") or [{}])[0]
    if not stamps or not quote:
        return pd.DataFrame()
    frame = pd.DataFrame(
        {
            "Open": quote.get("open") or [],
            "High": quote.get("high") or [],
            "Low": quote.get("low") or [],
            "Close": quote.get("close") or [],
            "Volume": quote.get("volume") or [],
        },
        index=pd.to_datetime(stamps, unit="s"),
    )
    return _normalize_ohlcv(frame, symbol)


@lru_cache(maxsize=128)
def download_history(symbol: str, start: str, end: str) -> pd.DataFrame:
    symbol = map_ticker(symbol)
    raw = yf.download(
        symbol,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    out = _normalize_ohlcv(raw, symbol)
    if out.empty:
        out = _from_yahoo_chart(symbol, start, end)
    if out.empty:
        raise ValueError(f"No price history for {symbol} between {start} and {end}")
    return out


def load_universe(symbols: list[str], start: str, end: str) -> dict[str, pd.DataFrame]:
    """Load every priceable name. Delisted tickers are skipped instead of aborting."""
    out: dict[str, pd.DataFrame] = {}
    skipped: list[str] = []
    for raw in symbols:
        sym = map_ticker(raw)
        if not sym or sym in out:
            continue
        try:
            hist = download_history(sym, start, end)
        except ValueError:
            skipped.append(sym)
            continue
        if hist is None or hist.empty:
            skipped.append(sym)
            continue
        out[sym] = hist
    if len(out) < 2:
        detail = f"; skipped {', '.join(skipped)}" if skipped else ""
        raise ValueError(f"Need at least 2 tickers with price history{detail}")
    return out


def tradable_symbols(symbols: list[str]) -> list[str]:
    """Keep names Yahoo can still price. Used when auto-building the Pelosi book."""
    mapped: list[str] = []
    seen: set[str] = set()
    for raw in symbols:
        sym = map_ticker(raw)
        if not sym or sym in seen:
            continue
        seen.add(sym)
        mapped.append(sym)
    key = tuple(mapped)
    now = datetime.now(timezone.utc)
    cached = _tradable_cache.get(key)
    if cached and now - cached[0] <= _TRADABLE_TTL:
        return list(cached[1])

    keep: list[str] = []
    if mapped:
        data = yf.download(
            mapped,
            period="1mo",
            auto_adjust=True,
            progress=False,
            threads=False,
        )
        if data is not None and not data.empty:
            if isinstance(data.columns, pd.MultiIndex):
                closes = data["Close"]
            else:
                closes = data[["Close"]].copy()
                closes.columns = mapped[:1]
            for sym in mapped:
                if sym not in closes.columns:
                    continue
                series = closes[sym].dropna()
                if len(series) and float(series.iloc[-1]) > 0:
                    keep.append(sym)
        if len(keep) < 2:
            keep = []
            for sym in mapped:
                try:
                    hist = download_history(
                        sym,
                        (datetime.now(timezone.utc) - timedelta(days=40)).strftime("%Y-%m-%d"),
                        (datetime.now(timezone.utc) + timedelta(days=1)).strftime("%Y-%m-%d"),
                    )
                except ValueError:
                    continue
                if hist is not None and not hist.empty:
                    keep.append(sym)
    _tradable_cache[key] = (now, keep)
    return list(keep)


def last_finite_price(series: pd.Series) -> float:
    vals = series.to_numpy(dtype=float, copy=False)
    for value in vals[::-1]:
        if np.isfinite(value) and value > 0:
            return float(value)
    return float("nan")


def aligned_close_panel(histories: dict[str, pd.DataFrame]) -> pd.DataFrame:
    closes = {sym: df["Close"] for sym, df in histories.items()}
    panel = pd.DataFrame(closes)
    panel = panel.dropna(axis=1, how="all").dropna(how="all")
    panel.index = pd.to_datetime(panel.index)
    return panel.sort_index()


def aligned_field_panel(histories: dict[str, pd.DataFrame], field: str) -> pd.DataFrame:
    series = {sym: df[field] for sym, df in histories.items() if field in df.columns}
    panel = pd.DataFrame(series)
    panel.index = pd.to_datetime(panel.index)
    return panel


def aligned_volume_panel(histories: dict[str, pd.DataFrame]) -> pd.DataFrame:
    volumes = {sym: df["Volume"] for sym, df in histories.items()}
    panel = pd.DataFrame(volumes)
    panel.index = pd.to_datetime(panel.index)
    return panel.fillna(0.0)
