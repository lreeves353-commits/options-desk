"""Persistent equity / event history for the monitor."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path


def append_equity(path: str | Path, equity: float, cash: float, open_positions: int, source: str = "paper") -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "equity": round(float(equity), 2),
        "cash": round(float(cash), 2),
        "open_positions": int(open_positions),
        "source": source,
    }
    with p.open("a") as f:
        f.write(json.dumps(row) + "\n")


def load_equity_history(path: str | Path, limit: int = 2000) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    rows: list[dict] = []
    with p.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows[-limit:]


def seed_from_backtest_csv(
    csv_path: str | Path,
    history_path: str | Path,
    force: bool = False,
) -> int:
    """Load backtest equity curve into history once so the dashboard isn't empty."""
    hist = Path(history_path)
    if hist.exists() and hist.stat().st_size > 0 and not force:
        return 0
    csv_p = Path(csv_path)
    if not csv_p.exists():
        return 0

    hist.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with csv_p.open() as f, hist.open("w") as out:
        reader = csv.DictReader(f)
        for row in reader:
            # equity_curve.csv: date index + equity column (pandas Series export)
            keys = list(row.keys())
            date_key = keys[0]
            eq_key = "equity" if "equity" in row else keys[-1]
            ts = row[date_key]
            try:
                equity = float(row[eq_key])
            except (TypeError, ValueError):
                continue
            out.write(
                json.dumps(
                    {
                        "ts": f"{ts}T21:00:00+00:00" if "T" not in ts else ts,
                        "equity": round(equity, 2),
                        "cash": round(equity, 2),
                        "open_positions": 0,
                        "source": "backtest",
                    }
                )
                + "\n"
            )
            count += 1
    return count


def load_json(path: str | Path, default=None):
    p = Path(path)
    if not p.exists():
        return default
    return json.loads(p.read_text())