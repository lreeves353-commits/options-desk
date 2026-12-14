"""Nancy Pelosi STOCK Act disclosures for copy-trading.

Prefer clerk-parsed sources:
1. House Clerk yearly PTR index (official filing dates + PDF links)
2. OptimistFi yearly House JSON (transactions parsed from those PTRs)
3. Capitol Stock Watch and Tracefour as supplements
4. Cache on disk so Render cycles do not hammer the feeds
"""

from __future__ import annotations

import csv
import io
import json
import ssl
import subprocess
import threading
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .market_data import map_ticker

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CACHE_FILE = DATA_DIR / "pelosi_trades.json"
SEED_FILE = Path(__file__).resolve().parent / "pelosi_seed.json"
CACHE_TTL = timedelta(hours=6)

CSW_CSV = "https://www.capitolstockwatch.com/data/open-data/congress_trades_latest.csv"
TRACEFOUR = "https://tracefour.com/v1/congress/nancy-pelosi"
HOUSE_CLERK = "https://disclosures-clerk.house.gov/"
CLERK_XML = "https://disclosures-clerk.house.gov/public_disc/financial-pdfs/{year}FD.xml"
CLERK_PTR = "https://disclosures-clerk.house.gov/public_disc/ptr-pdfs/{year}/{doc_id}.pdf"
OPTIMIST = "https://mcp.optimistfi.com/datasets/house/{year}.json"
FEED_START_YEAR = 2018

_lock = threading.Lock()
_mem: dict[str, Any] | None = None

_UA = "options-desk/1.0 (paper copy of public STOCK Act filings)"


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _get(url: str, timeout: int = 25) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": _UA, "Accept": "*/*"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except Exception as first:
        # Local Python often fails CA verify; curl uses the system trust store.
        try:
            ctx = ssl._create_unverified_context()
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                return resp.read()
        except Exception:
            pass
        try:
            out = subprocess.check_output(
                ["curl", "-fsSL", "-A", _UA, "--max-time", str(timeout), url],
                stderr=subprocess.STDOUT,
            )
        except Exception as curl_exc:
            raise first from curl_exc
        if not out:
            raise first
        return out


def _parse_date(raw: str | None) -> date | None:
    if not raw:
        return None
    text = str(raw).strip()
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        pass
    for fmt in ("%m/%d/%Y", "%m/%d/%y", "%Y/%m/%d"):
        try:
            return datetime.strptime(text[:10] if fmt.startswith("%Y") else text, fmt).date()
        except ValueError:
            continue
    return None


def _norm_ticker(raw: Any) -> str:
    ticker = str(raw or "").strip().upper()
    if ticker in {"", "N/A", "NA", "NONE", "--"}:
        return ""
    ticker = "".join(ch for ch in ticker if ch.isalnum() or ch in ".-")[:12]
    return map_ticker(ticker)


def _is_buy(kind: str) -> bool:
    k = kind.lower()
    return "purchase" in k or k in {"buy", "p"}


def _is_sell(kind: str) -> bool:
    k = kind.lower()
    return "sale" in k or "sell" in k or k in {"s"}


def _row(
    *,
    ticker: str,
    transaction_date: str,
    disclosure_date: str,
    kind: str,
    asset: str,
    amount: str,
    amount_min: float | None,
    amount_max: float | None,
    owner: str,
    source: str,
    source_link: str,
) -> dict[str, Any] | None:
    ticker = _norm_ticker(ticker)
    traded = _parse_date(transaction_date)
    filed = _parse_date(disclosure_date) or traded
    if not ticker or not traded or not filed:
        return None
    if _is_buy(kind):
        side = "buy"
    elif _is_sell(kind):
        side = "sell"
    else:
        side = "other"
    mid = None
    if amount_min is not None and amount_max is not None:
        mid = (float(amount_min) + float(amount_max)) / 2.0
    elif amount_min is not None:
        mid = float(amount_min)
    return {
        "ticker": ticker,
        "transaction_date": traded.isoformat(),
        "disclosure_date": filed.isoformat(),
        "side": side,
        "kind": kind,
        "asset": asset,
        "amount": amount,
        "amount_min": amount_min,
        "amount_max": amount_max,
        "amount_mid": mid,
        "owner": owner or "",
        "source": source,
        "source_link": source_link,
    }


def _from_csw_csv(raw: bytes) -> list[dict[str, Any]]:
    text = raw.decode("utf-8", errors="replace")
    rows: list[dict[str, Any]] = []
    for rec in csv.DictReader(io.StringIO(text)):
        if "pelosi" not in str(rec.get("filer_name") or "").lower():
            continue
        item = _row(
            ticker=rec.get("ticker") or "",
            transaction_date=rec.get("transaction_date") or "",
            disclosure_date=rec.get("filing_date") or "",
            kind=str(rec.get("transaction_type") or ""),
            asset=str(rec.get("security_type") or rec.get("asset_name") or ""),
            amount=str(rec.get("amount_range") or ""),
            amount_min=_to_float(rec.get("amount_min_usd")),
            amount_max=_to_float(rec.get("amount_max_usd")),
            owner="",
            source="house_clerk_via_capitolstockwatch",
            source_link=str(rec.get("filing_url") or HOUSE_CLERK),
        )
        if item:
            rows.append(item)
    return rows


def _amount_label(lo: float | None, hi: float | None) -> str:
    if lo is None and hi is None:
        return ""
    if lo is not None and hi is not None:
        return f"${lo:,.0f} - ${hi:,.0f}"
    if lo is not None:
        return f"${lo:,.0f}+"
    return f"up to ${hi:,.0f}"


def _clerk_pdf(year: int | str, doc_id: str) -> str:
    return CLERK_PTR.format(year=year, doc_id=doc_id)


def _doc_id_from_link(link: str) -> str:
    text = str(link or "").rstrip("/")
    if not text:
        return ""
    name = text.rsplit("/", 1)[-1]
    if name.lower().endswith(".pdf"):
        name = name[:-4]
    return name if name.isdigit() else ""


def _from_clerk_index(raw: bytes) -> dict[str, dict[str, str]]:
    root = ET.fromstring(raw)
    out: dict[str, dict[str, str]] = {}
    for member in root:
        vals = {child.tag: (child.text or "").strip() for child in member}
        if vals.get("Last") != "Pelosi" or vals.get("First") != "Nancy":
            continue
        if vals.get("FilingType") != "P":
            continue
        doc_id = str(vals.get("DocID") or "").strip()
        filed = _parse_date(vals.get("FilingDate"))
        year = str(vals.get("Year") or "")
        if not doc_id or not filed:
            continue
        out[doc_id] = {
            "filing_date": filed.isoformat(),
            "year": year or str(filed.year),
            "source_link": _clerk_pdf(year or filed.year, doc_id),
        }
    return out


def _from_optimist(raw: bytes, year: int) -> list[dict[str, Any]]:
    payload = json.loads(raw.decode("utf-8"))
    rows: list[dict[str, Any]] = []
    for rec in payload.get("transactions") or []:
        if str(rec.get("politician") or "").strip().lower() != "nancy pelosi":
            continue
        ticker = rec.get("ticker") or ""
        if not ticker:
            continue
        kind = str(rec.get("txn_type") or "")
        asset_type = str(rec.get("asset_type") or "")
        asset = str(rec.get("asset") or asset_type)
        if asset_type == "OP" or "option" in asset.lower():
            asset = f"option {asset}".strip()
        elif asset_type == "ST":
            asset = asset or "stock"
        doc_id = str(rec.get("doc_id") or "").strip()
        filed = rec.get("filing_date") or rec.get("disclosure_date") or ""
        item = _row(
            ticker=ticker,
            transaction_date=rec.get("txn_date") or "",
            # Copy on the public clerk filing date, not the member notification date.
            disclosure_date=filed,
            kind=kind,
            asset=asset,
            amount=_amount_label(_to_float(rec.get("amount_low")), _to_float(rec.get("amount_high"))),
            amount_min=_to_float(rec.get("amount_low")),
            amount_max=_to_float(rec.get("amount_high")),
            owner=str(rec.get("owner") or ""),
            source="house_clerk_via_optimistfi",
            source_link=_clerk_pdf(year, doc_id) if doc_id else HOUSE_CLERK,
        )
        if item:
            if doc_id:
                item["doc_id"] = doc_id
            rows.append(item)
    return rows


def _apply_clerk_index(
    rows: list[dict[str, Any]], index: dict[str, dict[str, str]]
) -> list[dict[str, Any]]:
    if not index:
        return rows
    for row in rows:
        doc_id = str(row.get("doc_id") or _doc_id_from_link(row.get("source_link") or ""))
        hit = index.get(doc_id)
        if not hit:
            continue
        row["doc_id"] = doc_id
        row["disclosure_date"] = hit["filing_date"]
        row["source_link"] = hit["source_link"]
    return rows


def _from_tracefour(raw: bytes) -> list[dict[str, Any]]:
    payload = json.loads(raw.decode("utf-8"))
    trades = ((payload.get("data") or {}).get("trades")) or []
    rows: list[dict[str, Any]] = []
    for rec in trades:
        item = _row(
            ticker=rec.get("ticker") or "",
            transaction_date=rec.get("transactionDate") or "",
            disclosure_date=rec.get("disclosureDate") or "",
            kind=str(rec.get("type") or ""),
            asset=str(rec.get("assetType") or rec.get("assetDescription") or ""),
            amount=str(rec.get("amountLabel") or ""),
            amount_min=_to_float(rec.get("amountMin")),
            amount_max=_to_float(rec.get("amountMax")),
            owner=str(rec.get("owner") or ""),
            source="house_clerk_via_tracefour",
            source_link=str(rec.get("sourceLink") or HOUSE_CLERK),
        )
        if item:
            rows.append(item)
    return rows


def _to_float(raw: Any) -> float | None:
    if raw is None or raw == "":
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _merge(primary: list[dict[str, Any]], extra: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str, str, str]] = set()
    out: list[dict[str, Any]] = []
    for row in primary + extra:
        key = (
            row["ticker"],
            row["transaction_date"],
            row["side"],
            row.get("amount") or "",
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    out.sort(key=lambda r: (r["disclosure_date"], r["transaction_date"]), reverse=True)
    return out


def _cache_is_current(payload: dict[str, Any] | None) -> bool:
    if not payload or not payload.get("trades"):
        return False
    names = {
        str(feed.get("name") or "")
        for feed in ((payload.get("sources") or {}).get("feeds") or [])
    }
    return "OptimistFi" in names and "House Clerk PTRs" in names


def _load_cache() -> dict[str, Any] | None:
    if not CACHE_FILE.exists():
        return None
    try:
        payload = json.loads(CACHE_FILE.read_text())
    except (json.JSONDecodeError, OSError):
        return None
    if not _cache_is_current(payload):
        return None
    fetched = payload.get("fetched_at")
    try:
        ts = datetime.fromisoformat(str(fetched))
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        if _now() - ts > CACHE_TTL:
            return None
    except ValueError:
        return None
    return payload


def _save_cache(payload: dict[str, Any]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_FILE.write_text(json.dumps(payload, indent=2))


def fetch_pelosi_trades(*, force: bool = False) -> dict[str, Any]:
    global _mem
    with _lock:
        if not force and _mem is not None and _cache_is_current(_mem):
            fetched = _mem.get("fetched_at")
            try:
                ts = datetime.fromisoformat(str(fetched))
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=timezone.utc)
                if _now() - ts <= CACHE_TTL:
                    return _mem
            except ValueError:
                pass
        if not force:
            cached = _load_cache()
            if cached:
                _mem = cached
                return cached

        errors: list[str] = []
        years = list(range(FEED_START_YEAR, _now().year + 1))
        clerk_index: dict[str, dict[str, str]] = {}
        optimist: list[dict[str, Any]] = []
        csw: list[dict[str, Any]] = []
        tf: list[dict[str, Any]] = []

        def _fetch_year(year: int) -> tuple[int, dict[str, dict[str, str]], list[dict[str, Any]], list[str]]:
            local_errors: list[str] = []
            index: dict[str, dict[str, str]] = {}
            rows: list[dict[str, Any]] = []
            try:
                index = _from_clerk_index(_get(CLERK_XML.format(year=year), timeout=40))
            except Exception as exc:  # noqa: BLE001
                local_errors.append(f"clerk {year}: {exc}")
            try:
                rows = _from_optimist(_get(OPTIMIST.format(year=year), timeout=60), year)
            except Exception as exc:  # noqa: BLE001
                local_errors.append(f"optimistfi {year}: {exc}")
            return year, index, rows, local_errors

        with ThreadPoolExecutor(max_workers=6) as pool:
            futures = [pool.submit(_fetch_year, year) for year in years]
            for fut in as_completed(futures):
                _year, index, rows, local_errors = fut.result()
                clerk_index.update(index)
                optimist.extend(rows)
                errors.extend(local_errors)

        try:
            csw = _from_csw_csv(_get(CSW_CSV, timeout=40))
        except Exception as exc:  # noqa: BLE001 — keep the other feed alive
            errors.append(f"capitolstockwatch: {exc}")
        try:
            tf = _from_tracefour(_get(TRACEFOUR, timeout=40))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"tracefour: {exc}")

        # Clerk-parsed OptimistFi is primary; older aggregators fill gaps.
        trades = _apply_clerk_index(_merge(optimist, _merge(csw, tf)), clerk_index)
        payload = {
            "ok": bool(trades),
            "member": "Nancy Pelosi",
            "bioguide": "P000197",
            "sources": {
                "primary": "U.S. House Clerk PTRs",
                "feeds": [
                    {
                        "name": "House Clerk PTRs",
                        "url": HOUSE_CLERK,
                        "note": "Official yearly PTR index and filing PDFs",
                    },
                    {
                        "name": "OptimistFi",
                        "url": OPTIMIST.format(year=_now().year),
                        "note": "House Clerk PTR transactions parsed from the official PDFs",
                    },
                    {
                        "name": "Capitol Stock Watch",
                        "url": CSW_CSV,
                        "note": "Parsed House Clerk periodic transaction reports",
                    },
                    {
                        "name": "Tracefour",
                        "url": TRACEFOUR,
                        "note": "Free STOCK Act JSON with clerk PDF links",
                    },
                ],
                "skipped": "Quiver Quant is JS-only and has no public JSON feed",
            },
            "fetched_at": _now().isoformat(),
            "errors": errors,
            "count": len(trades),
            "trades": trades,
            "tickers": pelosi_tickers(trades),
        }
        if trades:
            _save_cache(payload)
            _mem = payload
            return payload
        # Last resort: stale cache even if TTL expired, then the bundled seed.
        for fallback in (CACHE_FILE, SEED_FILE):
            if not fallback.exists():
                continue
            try:
                stale = json.loads(fallback.read_text())
            except (json.JSONDecodeError, OSError):
                continue
            if stale.get("trades"):
                stale["stale"] = True
                stale["errors"] = errors
                stale["tickers"] = pelosi_tickers(stale.get("trades") or [])
                _mem = stale
                return stale
        _mem = payload
        return payload


def pelosi_tickers(trades: list[dict[str, Any]] | None = None) -> list[str]:
    rows = trades if trades is not None else fetch_pelosi_trades().get("trades") or []
    out: list[str] = []
    seen: set[str] = set()
    for row in rows:
        ticker = _norm_ticker(row.get("ticker"))
        if not ticker or ticker in seen:
            continue
        seen.add(ticker)
        out.append(ticker)
        if len(out) >= 30:
            break
    if len(out) < 2:
        out = ["NVDA", "AAPL", "GOOGL", "AMZN", "MSFT"]
    return out


def _asof_date(asof: Any) -> date:
    if isinstance(asof, date) and not isinstance(asof, datetime):
        return asof
    if hasattr(asof, "date"):
        return asof.date()
    parsed = _parse_date(str(asof))
    return parsed or date.today()


def disclosed_buys(asof: Any, trades: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Purchases the public could copy on `asof` (disclosure date, no look-ahead)."""
    day = _asof_date(asof)
    rows = trades if trades is not None else fetch_pelosi_trades().get("trades") or []
    # Latest disclosed sale per ticker, used to drop stale buys.
    last_sell: dict[str, date] = {}
    for row in rows:
        if row.get("side") != "sell":
            continue
        filed = _parse_date(row.get("disclosure_date"))
        if not filed or filed > day:
            continue
        ticker = row["ticker"]
        prev = last_sell.get(ticker)
        if prev is None or filed > prev:
            last_sell[ticker] = filed

    best: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row.get("side") != "buy":
            continue
        filed = _parse_date(row.get("disclosure_date"))
        if not filed or filed > day:
            continue
        ticker = row["ticker"]
        sold = last_sell.get(ticker)
        if sold and sold >= filed:
            continue
        prev = best.get(ticker)
        if prev is None or filed > _parse_date(prev["disclosure_date"]):  # type: ignore[operator]
            best[ticker] = row
    out = list(best.values())
    out.sort(key=lambda r: float(r.get("amount_mid") or 0.0), reverse=True)
    return out


def disclosed_sale_after(ticker: str, opened_on: date, asof: date) -> bool:
    ticker = _norm_ticker(ticker)
    rows = fetch_pelosi_trades().get("trades") or []
    for row in rows:
        if row.get("ticker") != ticker or row.get("side") != "sell":
            continue
        filed = _parse_date(row.get("disclosure_date"))
        if not filed:
            continue
        if opened_on <= filed <= asof:
            return True
    return False
