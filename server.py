"""
Sheetless FastAPI Batch Server for Railway LinkedIn Company Scraping.

Replaces Google Sheets polling & Google Drive HTML uploads with:
  - Direct async batch scraping endpoint: POST /scrape/batch
  - Shared aiohttp ClientSession (connection pooling, up to 25-40 concurrent fetches)
  - 48-hour (2-day) in-memory TTL cache + hourly & daily memory cleanup (gc.collect + malloc_trim)
  - In-flight Future deduplication when concurrent requests ask for the same LinkedIn URL
  - Reuses extract_fields() from linkedinAutomation.py (no duplicated parsing logic)
"""

import asyncio
from contextlib import asynccontextmanager
import gc
import hmac
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import aiohttp
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

from linkedinAutomation import HEADERS, SPREADSHEET_ID, extract_fields, open_sheet

CACHE_TTL_SEC = float(os.getenv("CACHE_TTL_SEC", str(48 * 3600)))  # 2 days max retention
CLEANUP_INTERVAL_SEC = float(os.getenv("CLEANUP_INTERVAL_SEC", "3600"))  # Hourly TTL sweep
MAX_CONCURRENT_SCRAPES = max(1, int(os.getenv("MAX_CONCURRENT_SCRAPES", "30")))
SCRAPE_TIMEOUT_SEC = float(os.getenv("SCRAPE_TIMEOUT_SEC", "18.0"))
MAX_RETRIES = max(1, int(os.getenv("MAX_RETRIES", "2")))

_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}  # li_key -> (expires_at, record)
_IN_FLIGHT: Dict[str, asyncio.Future] = {}
_STATS: Dict[str, int] = {"hits": 0, "misses": 0, "purged": 0}

_HTTP_SESSION: Optional[aiohttp.ClientSession] = None
_SCRAPE_SEM: Optional[asyncio.Semaphore] = None
_CLEANUP_TASK: Optional[asyncio.Task] = None
_SHEET_FLUSH_TASK: Optional[asyncio.Task] = None
_SHEET_QUEUE: Optional[asyncio.Queue] = None
_SHEET_FLUSH_INTERVAL_SEC = float(os.getenv("SHEET_FLUSH_INTERVAL_SEC", "30"))

_libc = None
if sys.platform.startswith("linux"):
    try:
        import ctypes
        _libc = ctypes.CDLL("libc.so.6")
    except Exception:
        _libc = None


def _trim_os_memory() -> None:
    gc.collect()
    if _libc is not None and hasattr(_libc, "malloc_trim"):
        try:
            _libc.malloc_trim(0)
        except Exception:
            pass


def normalize_linkedin_url(url: str) -> str:
    clean_url = str(url or "").strip().split("?")[0].rstrip("/")
    for suf in ("/about", "/people", "/jobs", "/posts", "/insights"):
        if clean_url.lower().endswith(suf):
            clean_url = clean_url[: -len(suf)]
    clean_url = re.sub(
        r"^(?:https?://)?(?:[a-z]{2,3}\.)?linkedin\.com",
        "https://www.linkedin.com",
        clean_url,
        flags=re.I,
    )
    return clean_url


def normalize_linkedin_key(url: str) -> str:
    s = str(url or "").strip().lower().split("?")[0].rstrip("/")
    if not s:
        return ""
    m = re.search(r"linkedin\.com/company/([^/]+)", s)
    if m:
        return f"linkedin.com/company/{m.group(1)}"
    s = s.replace("https://", "").replace("http://", "")
    return s[4:] if s.startswith("www.") else s


def purge_expired_cache(now: Optional[float] = None) -> int:
    """Remove all cached LinkedIn entries older than 48 hours and reclaim RAM."""
    ts = now if now is not None else time.time()
    expired_keys = [k for k, (exp, _) in list(_CACHE.items()) if exp <= ts]
    for k in expired_keys:
        _CACHE.pop(k, None)
    if expired_keys:
        _STATS["purged"] += len(expired_keys)
        _trim_os_memory()
    return len(expired_keys)


async def _get_http_session() -> aiohttp.ClientSession:
    global _HTTP_SESSION
    if _HTTP_SESSION is None or _HTTP_SESSION.closed:
        connector = aiohttp.TCPConnector(limit=MAX_CONCURRENT_SCRAPES + 16, ttl_dns_cache=300)
        _HTTP_SESSION = aiohttp.ClientSession(
            connector=connector,
            timeout=aiohttp.ClientTimeout(total=SCRAPE_TIMEOUT_SEC),
        )
    return _HTTP_SESSION


def _get_scrape_sem() -> asyncio.Semaphore:
    global _SCRAPE_SEM
    if _SCRAPE_SEM is None:
        _SCRAPE_SEM = asyncio.Semaphore(MAX_CONCURRENT_SCRAPES)
    return _SCRAPE_SEM


async def _fetch_once(session: aiohttp.ClientSession, clean_url: str) -> Tuple[Optional[Dict[str, Any]], str]:
    try:
        async with _get_scrape_sem():
            async with session.get(clean_url, headers=HEADERS, allow_redirects=True) as resp:
                final = str(resp.url).lower()
                if "/uas/login" in final or "challenge.linkedin.com" in final or "/login?" in final:
                    return None, "blocked_login"
                if resp.status == 404:
                    return None, "not_found"
                if resp.status != 200:
                    return None, f"http_{resp.status}"
                raw_html = await resp.text(errors="replace")
    except Exception as e:
        return None, f"err_{type(e).__name__}"

    og_title_m = re.search(r'<meta\s+property="og:title"\s+content="([^"]*)"', raw_html)
    if og_title_m and og_title_m.group(1).startswith("LinkedIn Login"):
        return None, "blocked_login"
    if re.search(r"<title>\s*Checking your browser", raw_html[:5000], re.IGNORECASE):
        return None, "blocked_captcha"

    fields = await asyncio.to_thread(extract_fields, raw_html, clean_url)
    return fields, ""


async def scrape_linkedin_async(linkedin_url: str) -> Dict[str, Any]:
    clean_url = normalize_linkedin_url(linkedin_url)
    session = await _get_http_session()
    fields, note = None, ""
    for attempt in range(MAX_RETRIES):
        fields, note = await _fetch_once(session, clean_url)
        if fields or note in ("not_found", "blocked_login", "blocked_captcha"):
            break
        if attempt + 1 < MAX_RETRIES:
            await asyncio.sleep(1.5)

    if not fields:
        return {"status": "error", "note": note or "empty", "fields": {}}

    status = "done" if (fields.get("employees_on_linkedin") or fields.get("name")) else "error"
    final_note = note if status == "done" else (note or "no_core_fields")
    return {"status": status, "note": final_note, "fields": fields}


async def _resolve_one_linkedin(linkedin_url: str) -> Dict[str, Any]:
    li_k = normalize_linkedin_key(linkedin_url)
    if not li_k or "linkedin.com/company/" not in li_k:
        return {"status": "skipped", "note": "invalid_url", "fields": {}, "cached": False}

    now = time.time()
    cached = _CACHE.get(li_k)
    if cached is not None and cached[0] > now:
        _STATS["hits"] += 1
        rec = dict(cached[1])
        rec["cached"] = True
        return rec

    _STATS["misses"] += 1
    existing_fut = _IN_FLIGHT.get(li_k)
    if existing_fut is not None:
        rec = dict(await asyncio.shield(existing_fut))
        return rec

    loop = asyncio.get_running_loop()
    fut: asyncio.Future = loop.create_future()
    _IN_FLIGHT[li_k] = fut
    try:
        res = await scrape_linkedin_async(linkedin_url)
        record = {
            "status": str(res.get("status") or "error"),
            "note": str(res.get("note") or ""),
            "fields": res.get("fields") or {},
            "cached": False,
        }
        # Cache done hits & permanent not_found/login results for 48h; brief 10m cache on transient http_429/errors
        ttl = CACHE_TTL_SEC if (record["status"] == "done" or record["note"] == "not_found") else 600.0
        _CACHE[li_k] = (time.time() + ttl, record)
        if record["status"] == "done" and _SHEET_QUEUE is not None and SPREADSHEET_ID:
            try:
                _SHEET_QUEUE.put_nowait((linkedin_url, record))
            except Exception:
                pass
        if not fut.done():
            fut.set_result(record)
        return dict(record)
    except Exception as exc:
        err_rec = {"status": "error", "note": f"err_{type(exc).__name__}", "fields": {}, "cached": False}
        if not fut.done():
            fut.set_result(err_rec)
        return err_rec
    finally:
        _IN_FLIGHT.pop(li_k, None)


def _format_sheet_row(domain: str, li_url: str, record: Dict[str, Any]) -> List[Any]:
    import json as _json
    f = record.get("fields") or {}
    fd = f.get("fetch_date") or {}
    fetch_str = (
        f"{fd.get('day','')}/{fd.get('month','')}/{fd.get('year','')} "
        f"{fd.get('hours',''):02}:{fd.get('minutes',''):02}"
        if fd else ""
    )
    def _j(v):
        return _json.dumps(v, ensure_ascii=False) if v else ""

    return [
        domain, li_url, "closed", record.get("status", "done"),
        f.get("name", ""), f.get("company_size", ""), f.get("lidb_reference_id", ""),
        f.get("tagline", ""), f.get("followers", ""), f.get("employees_on_linkedin", ""),
        f.get("industry", ""), f.get("headquarters", ""), f.get("country_code", ""),
        f.get("founded_year", ""), f.get("website", ""), str(f.get("about", "") or "")[:49000],
        f.get("organization_type", ""), f.get("type", ""), f.get("specialties", ""),
        f.get("logo", ""), _j(f.get("locations")), _j(f.get("affiliated_pages")),
        _j(f.get("job_posts")), f.get("funding_source_crunchbase_url", ""),
        f.get("funding_investors", ""), f.get("funding_rounds_count", ""),
        f.get("funding_last_round_type", ""), f.get("funding_last_round_date", ""),
        f.get("funding_last_round_amount", ""), _j(f.get("funding_rounds")),
        _j(f.get("similar_companies")), _j(f.get("employees")),
        "", fetch_str, str(record.get("note", "") or "")[:200],
    ]


async def _periodic_sheet_flush_loop() -> None:
    """Non-blocking background task that batches newly scraped LinkedIn rows into Google Sheets."""
    ws = None
    while True:
        try:
            await asyncio.sleep(_SHEET_FLUSH_INTERVAL_SEC)
            if _SHEET_QUEUE is None or _SHEET_QUEUE.empty() or not SPREADSHEET_ID:
                continue
            batch_items = []
            while not _SHEET_QUEUE.empty() and len(batch_items) < 100:
                batch_items.append(_SHEET_QUEUE.get_nowait())
            if not batch_items:
                continue

            rows_to_append = []
            for li_url, rec in batch_items:
                f = rec.get("fields") or {}
                dom = str(f.get("website") or "").strip()
                rows_to_append.append(_format_sheet_row(dom, li_url, rec))

            def _append_sync():
                nonlocal ws
                if ws is None:
                    ws = open_sheet()
                ws.append_rows(rows_to_append, value_input_option="RAW")

            try:
                await asyncio.to_thread(_append_sync)
            except Exception as e:
                ws = None
                print(f"[sheet_flush] warning: {e}", flush=True)
        except asyncio.CancelledError:
            break
        except Exception:
            pass


async def _periodic_cleanup_loop() -> None:
    while True:
        try:
            await asyncio.sleep(CLEANUP_INTERVAL_SEC)
            purge_expired_cache()
        except asyncio.CancelledError:
            break
        except Exception:
            pass


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _CLEANUP_TASK, _SHEET_FLUSH_TASK, _SHEET_QUEUE
    _SHEET_QUEUE = asyncio.Queue(maxsize=2000)
    _CLEANUP_TASK = asyncio.create_task(_periodic_cleanup_loop())
    _SHEET_FLUSH_TASK = asyncio.create_task(_periodic_sheet_flush_loop())
    try:
        yield
    finally:
        for t in (_CLEANUP_TASK, _SHEET_FLUSH_TASK):
            if t is not None:
                t.cancel()
                try:
                    await t
                except asyncio.CancelledError:
                    pass
        _CLEANUP_TASK = None
        _SHEET_FLUSH_TASK = None
        if _HTTP_SESSION is not None and not _HTTP_SESSION.closed:
            await _HTTP_SESSION.close()


app = FastAPI(title="Railway LinkedIn Batch Scraper", version="2.0.0", lifespan=lifespan)


def _verify_auth(authorization: Optional[str] = Header(default=None)) -> None:
    expected = (
        os.getenv("RAILWAY_API_TOKEN", "").strip()
        or os.getenv("SERVICE_AUTH_TOKEN", "").strip()
    )
    if not expected:
        if os.getenv("RAILWAY_ALLOW_UNAUTHENTICATED", "false").strip().lower() in ("true", "1", "yes"):
            return
        raise HTTPException(status_code=503, detail="RAILWAY_API_TOKEN not configured")

    auth_val = (authorization or "").strip()
    prefix = "Bearer "
    if not auth_val.startswith(prefix):
        raise HTTPException(status_code=401, detail="Unauthorized")
    provided = auth_val[len(prefix) :].strip()
    if not hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8")):
        raise HTTPException(status_code=401, detail="Unauthorized")


class ScrapeItem(BaseModel):
    domain: str = ""
    linkedin_url: str


class BatchScrapeRequest(BaseModel):
    items: List[ScrapeItem] = Field(default_factory=list, max_length=200)


@app.get("/health")
async def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "cache_entries": len(_CACHE),
        "in_flight": len(_IN_FLIGHT),
        "hits": _STATS["hits"],
        "misses": _STATS["misses"],
        "purged": _STATS["purged"],
        "cache_ttl_hours": round(CACHE_TTL_SEC / 3600.0, 2),
    }


@app.post("/cache/cleanup", dependencies=[Depends(_verify_auth)])
async def manual_cleanup() -> Dict[str, Any]:
    purged = purge_expired_cache()
    _trim_os_memory()
    return {"status": "ok", "purged": purged, "remaining": len(_CACHE)}


@app.post("/scrape/batch", dependencies=[Depends(_verify_auth)])
async def scrape_batch(req: BatchScrapeRequest) -> Dict[str, Any]:
    t0 = time.monotonic()
    unique_by_key: Dict[str, str] = {}
    for it in req.items:
        lk = normalize_linkedin_key(it.linkedin_url)
        if lk and "linkedin.com/company/" in lk and lk not in unique_by_key:
            unique_by_key[lk] = it.linkedin_url

    keys = list(unique_by_key.keys())
    resolved = await asyncio.gather(*(_resolve_one_linkedin(unique_by_key[k]) for k in keys))
    results = {k: r for k, r in zip(keys, resolved)}
    return {
        "status": "ok",
        "results": results,
        "count": len(results),
        "duration_ms": round((time.monotonic() - t0) * 1000, 1),
    }
