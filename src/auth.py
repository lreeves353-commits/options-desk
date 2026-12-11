"""File-backed email accounts + cookie sessions for the paper desk."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
USERS_FILE = DATA_DIR / "users.json"
SESSIONS_FILE = DATA_DIR / "sessions.json"

COOKIE_NAME = "desk_session"
SESSION_DAYS = 14
_PBKDF2_ITERS = 200_000
_lock = threading.Lock()

# Only this account may read activity logs (IP + login history).
LOGS_ADMIN_EMAIL = "lreeves353@hotmail.com"

_EMAIL_RE = re.compile(r"^[a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,}$")


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime | None = None) -> str:
    return (dt or _now()).isoformat()


def _secret() -> bytes:
    raw = (
        os.environ.get("DESK_SESSION_SECRET")
        or os.environ.get("SESSION_SECRET")
        or ""
    ).strip()
    if not raw:
        path = DATA_DIR / ".session_secret"
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raw = path.read_text().strip()
        if not raw:
            raw = secrets.token_urlsafe(48)
            path.write_text(raw)
            try:
                path.chmod(0o600)
            except OSError:
                pass
    return raw.encode("utf-8")


def _load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return default


def _save_json(path: Path, payload: Any) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(path)


def hash_password(password: str, *, salt: str | None = None) -> str:
    salt_b = (salt or secrets.token_hex(16)).encode("utf-8")
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt_b,
        _PBKDF2_ITERS,
    )
    return f"pbkdf2_sha256${_PBKDF2_ITERS}${salt_b.decode()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, iters_s, salt, hexdigest = stored.split("$", 3)
        if algo != "pbkdf2_sha256":
            return False
        digest = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt.encode("utf-8"),
            int(iters_s),
        )
        return hmac.compare_digest(digest.hex(), hexdigest)
    except (ValueError, TypeError):
        return False


def normalize_email(raw: str) -> str:
    return str(raw or "").strip().lower()[:120]


def validate_email(raw: str) -> str:
    email = normalize_email(raw)
    if not _EMAIL_RE.match(email):
        raise ValueError("Enter a valid email address")
    return email


def can_view_logs(email: str | None) -> bool:
    return normalize_email(email or "") == LOGS_ADMIN_EMAIL


def client_ip(request: Any) -> str:
    """Best-effort client IP (Render / proxies put the real IP in X-Forwarded-For)."""
    headers = getattr(request, "headers", None) or {}
    forwarded = headers.get("x-forwarded-for") or headers.get("X-Forwarded-For")
    if forwarded:
        return forwarded.split(",")[0].strip()[:64]
    real = headers.get("x-real-ip") or headers.get("X-Real-IP")
    if real:
        return real.strip()[:64]
    client = getattr(request, "client", None)
    host = getattr(client, "host", None) if client else None
    return str(host or "unknown")[:64]


def create_user(email: str, password: str) -> dict[str, Any]:
    addr = validate_email(email)
    if len(password) < 8:
        raise ValueError("Password must be at least 8 characters")
    with _lock:
        db = _load_json(USERS_FILE, {"users": {}})
        users = db.setdefault("users", {})
        if addr in users:
            raise ValueError("An account with that email already exists")
        users[addr] = {
            "email": addr,
            "password_hash": hash_password(password),
            "created_at": _iso(),
        }
        _save_json(USERS_FILE, db)
    return {"email": addr, "created_at": users[addr]["created_at"]}


def authenticate(email: str, password: str) -> dict[str, Any] | None:
    addr = normalize_email(email)
    with _lock:
        db = _load_json(USERS_FILE, {"users": {}})
        user = (db.get("users") or {}).get(addr)
    if not user:
        return None
    if not verify_password(password, user.get("password_hash", "")):
        return None
    return {"email": user["email"], "created_at": user.get("created_at")}


def create_session(email: str, *, ip: str | None = None) -> str:
    token = secrets.token_urlsafe(32)
    expires = _now() + timedelta(days=SESSION_DAYS)
    with _lock:
        db = _load_json(SESSIONS_FILE, {"sessions": {}})
        sessions = db.setdefault("sessions", {})
        now = _now()
        stale = [
            key
            for key, row in sessions.items()
            if _parse_iso(row.get("expires_at")) <= now
        ]
        for key in stale:
            sessions.pop(key, None)
        sessions[token] = {
            "email": email,
            "created_at": _iso(),
            "expires_at": _iso(expires),
            "ip": ip or "unknown",
        }
        _save_json(SESSIONS_FILE, db)
    return token


def destroy_session(token: str | None) -> None:
    if not token:
        return
    with _lock:
        db = _load_json(SESSIONS_FILE, {"sessions": {}})
        sessions = db.setdefault("sessions", {})
        if token in sessions:
            sessions.pop(token, None)
            _save_json(SESSIONS_FILE, db)


def session_user(token: str | None) -> dict[str, Any] | None:
    if not token:
        return None
    with _lock:
        db = _load_json(SESSIONS_FILE, {"sessions": {}})
        row = (db.get("sessions") or {}).get(token)
        if not row:
            return None
        if _parse_iso(row.get("expires_at")) <= _now():
            (db.get("sessions") or {}).pop(token, None)
            _save_json(SESSIONS_FILE, db)
            return None
    email = row.get("email") or row.get("username")
    if not email:
        return None
    return {
        "email": email,
        "session_ip": row.get("ip"),
        "can_view_logs": can_view_logs(email),
    }


def _parse_iso(raw: str | None) -> datetime:
    if not raw:
        return datetime.fromtimestamp(0, tz=timezone.utc)
    try:
        return datetime.fromisoformat(raw)
    except ValueError:
        return datetime.fromtimestamp(0, tz=timezone.utc)


def cookie_settings(secure: bool = True) -> dict[str, Any]:
    return {
        "key": COOKIE_NAME,
        "httponly": True,
        "samesite": "lax",
        "secure": secure,
        "max_age": SESSION_DAYS * 24 * 3600,
        "path": "/",
    }
