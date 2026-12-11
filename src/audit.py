"""Append-only activity log with client IP + username."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
AUDIT_FILE = DATA_DIR / "activity.jsonl"
_lock = threading.Lock()
_MAX_READ = 500


def log_event(
    *,
    action: str,
    ip: str,
    email: str | None = None,
    username: str | None = None,
    detail: dict[str, Any] | None = None,
    path: str | None = None,
    method: str | None = None,
    status: int | None = None,
) -> None:
    account = email or username
    row = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "action": str(action)[:80],
        "ip": str(ip or "unknown")[:64],
        "email": (account or None),
        "username": (account or None),  # legacy alias
        "path": path,
        "method": method,
        "status": status,
        "detail": detail or {},
    }
    line = json.dumps(row, separators=(",", ":"))
    with _lock:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        with AUDIT_FILE.open("a") as out:
            out.write(line + "\n")


def recent_events(
    *,
    limit: int = 100,
    email: str | None = None,
) -> list[dict[str, Any]]:
    limit = max(1, min(int(limit), _MAX_READ))
    if not AUDIT_FILE.exists():
        return []
    with _lock:
        try:
            lines = AUDIT_FILE.read_text().splitlines()
        except OSError:
            return []
    want = (email or "").strip().lower() or None
    rows: list[dict[str, Any]] = []
    for line in reversed(lines):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if want:
            account = (row.get("email") or row.get("username") or "").lower()
            if account != want:
                continue
        rows.append(row)
        if len(rows) >= limit:
            break
    return rows
