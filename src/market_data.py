"""Historical underlying prices via yfinance."""

from __future__ import annotations

from functools import lru_cache

import pandas as pd
import yfinance as yf


@lru_cache(maxsize=64)
def download_history(symbol: str, start: str, end: str) -> pd.DataFrame:
    raw = yf.download(
        symbol,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    if raw.empty:
        raise ValueError(f"No price history for {symbol} between {start} and {end}")

    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = [c[0] for c in raw.columns]

    out = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
    out.index = pd.to_datetime(out.index).tz_localize(None)
    out["symbol"] = symbol
    return out.sort_index()


def load_universe(symbols: list[str], start: str, end: str) -> dict[str, pd.DataFrame]:
    return {sym: download_history(sym, start, end) for sym in symbols}


def aligned_close_panel(histories: dict[str, pd.DataFrame]) -> pd.DataFrame:
    closes = {sym: df["Close"] for sym, df in histories.items()}
    panel = pd.DataFrame(closes).dropna(how="any")
    panel.index = pd.to_datetime(panel.index)
    return panel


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