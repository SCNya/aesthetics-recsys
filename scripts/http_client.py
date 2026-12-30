#!/usr/bin/env python3
"""Shared HTTP client for the unofficial Kinopoisk API and PoiskKino.

kp_client.KPClient and pk_client.PKClient differ mainly in constants
(base URL, token file, quota file, default rate). Caching, rate limiting,
Retry-After, the circuit breaker and quota logging live here.

Cache policy: never cache 401/402/403 (or 408/429). Those statuses must
not be served from cache after a token change or a quota reset. Existing
poisoned entries are ignored and can be purged with purge_uncacheable().

Local daily_budget defaults to None (no local cap) so a 1000-item batch
is not blocked by an internal number. The run stops on a real API 402,
a quota-flavoured 429/403, or official quota headers/endpoint saying the
limit is used up. Optional daily_budget is a configurable safety cap only.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections import deque
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Optional, Union
from urllib.parse import urlencode

import requests

# Allow `python -m` and script imports to find collect_utils.
import sys

_SCRIPTS = Path(__file__).resolve().parent / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from collect_utils import (  # noqa: E402
    EXIT_AUTH,
    EXIT_CIRCUIT,
    EXIT_QUOTA,
    AuthDenied,
    CircuitOpen,
    QuotaExhausted,
    append_jsonl,
    atomic_write_json,
    msk_date,
    msk_now,
    msk_now_iso,
    resolve_project_root,
)

# Statuses that must never be persisted or replayed from cache.
NEVER_CACHE_STATUS = frozenset({400, 401, 402, 403, 408, 422, 429})
# Official documented unofficial-API daily cap (FREE). Not used as a local
# stop: we only trust the live API response / headers / quota endpoint.
DOCUMENTED_UNOFFICIAL_DAILY = 1_000_000

DEFAULT_MAX_RPS = 5.0
DEFAULT_CIRCUIT_THRESHOLD = 5
DEFAULT_TIMEOUT = 30.0

Params = Optional[Union[dict, list, tuple]]


class QuotaExceeded(QuotaExhausted, RuntimeError):
    """Alias kept for callers that still catch the old name."""


class ApiError(RuntimeError):
    def __init__(self, status: int, endpoint: str, body: Any = None, message: str = ""):
        self.status = status
        self.endpoint = endpoint
        self.body = body
        super().__init__(message or f"API error {status} for {endpoint}")


# Backwards-compatible names.
KPApiError = ApiError
PKApiError = ApiError


def parse_retry_after(value: Optional[str], now: Optional[datetime] = None) -> Optional[float]:
    """Return seconds from a Retry-After header (delta-seconds or HTTP-date)."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return max(0.0, float(text))
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        current = now or datetime.now(timezone.utc)
        if current.tzinfo is None:
            current = current.replace(tzinfo=timezone.utc)
        return max(0.0, (dt - current).total_seconds())
    except (TypeError, ValueError, OverflowError):
        return None


def should_cache_status(status: Optional[int]) -> bool:
    if status is None:
        return False
    if status in NEVER_CACHE_STATUS or status >= 500:
        return False
    return 200 <= status < 500


def cache_key(method: str, path: str, params: Params) -> str:
    raw = f"{method.upper()} {path}?{_stable_query(params)}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _stable_query(params: Params) -> str:
    return urlencode(_normalize_params(params), doseq=False)


def _normalize_params(params: Params) -> list[tuple[str, str]]:
    if not params:
        return []
    items: list[tuple[str, str]] = []
    if isinstance(params, (list, tuple)):
        for key, val in params:
            if val is None:
                continue
            if isinstance(val, (list, tuple)):
                for v in val:
                    if v is not None:
                        items.append((str(key), str(v)))
            else:
                items.append((str(key), str(val)))
    else:
        for key in sorted(params):
            val = params[key]
            if val is None:
                continue
            if isinstance(val, (list, tuple)):
                for v in val:
                    if v is not None:
                        items.append((str(key), str(v)))
            else:
                items.append((str(key), str(val)))
    items.sort(key=lambda kv: (kv[0], kv[1]))
    return items


class RateLimiter:
    """Sliding-window limiter that also supports max_rps < 1 (no IndexError)."""

    def __init__(self, max_rps: float = DEFAULT_MAX_RPS):
        if max_rps <= 0:
            raise ValueError("max_rps must be positive")
        self.max_rps = float(max_rps)
        self._times: deque[float] = deque()

    def wait(self) -> None:
        min_interval = 1.0 / self.max_rps
        if self.max_rps < 1:
            now = time.monotonic()
            if self._times:
                sleep_for = min_interval - (now - self._times[-1])
                if sleep_for > 0:
                    time.sleep(sleep_for)
            self._times.clear()
            self._times.append(time.monotonic())
            return
        cap = max(1, int(self.max_rps))
        window = 1.0
        while True:
            now = time.monotonic()
            while self._times and now - self._times[0] >= window:
                self._times.popleft()
            if len(self._times) < cap:
                self._times.append(now)
                return
            sleep_for = window - (now - self._times[0]) + 0.02
            time.sleep(max(sleep_for, 0.02))


def purge_uncacheable(cache_dir: Path, statuses: set[int] = None) -> list[dict]:
    """Delete cached responses with statuses that must not be cached.

    Returns one record per removed file. Existing 200/404 entries are left
    untouched so a rebuild can still run offline.
    """
    statuses = set(statuses or NEVER_CACHE_STATUS)
    removed: list[dict] = []
    cache_dir = Path(cache_dir)
    if not cache_dir.is_dir():
        return removed
    for path in sorted(cache_dir.rglob("*.json")):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if not isinstance(doc, dict):
            continue
        status = doc.get("status")
        try:
            status_i = int(status) if status is not None else None
        except (TypeError, ValueError):
            status_i = None
        if status_i in statuses:
            rec = {
                "path": str(path),
                "status": status_i,
                "endpoint": doc.get("endpoint") or doc.get("url"),
            }
            try:
                path.unlink()
                rec["removed"] = True
            except OSError as exc:
                rec["removed"] = False
                rec["error"] = type(exc).__name__
            removed.append(rec)
    return removed


class BaseHttpClient:
    """Rate-limited, cached GET client with a optional local daily cap."""

    token_header = "X-API-KEY"
    token_env: tuple[str, ...] = ()
    token_filename = ".token"
    log_filename = "api_log.jsonl"
    quota_filename = "quota_state.json"
    quota_log_filename = "quota_log.jsonl"
    cache_subdir = "dataset/raw/api_cache"
    default_max_rps = DEFAULT_MAX_RPS
    default_daily_budget: Optional[int] = None  # no local cap
    default_user_agent = "AestheticsRecsysCollector/1.0 (personal non-commercial film-dataset research)"
    non_quota_paths: frozenset[str] = frozenset()

    def __init__(
        self,
        root: Optional[Path | str] = None,
        daily_budget: Optional[int] = None,
        max_rps: float = None,
        timeout: float = DEFAULT_TIMEOUT,
        base_url: str = "",
        session_budget: Optional[int] = None,
        token: Optional[str] = None,
        circuit_threshold: int = DEFAULT_CIRCUIT_THRESHOLD,
        session: Optional[requests.Session] = None,
        user_agent: Optional[str] = None,
    ):
        self.root = resolve_project_root(Path(root) if root is not None else None)
        self.base_url = (base_url or "").rstrip("/")
        # None = no local cap (a 1000-item batch must not be blocked).
        self.daily_budget = None if daily_budget is None else int(daily_budget)
        self.timeout = timeout
        self.session_budget = session_budget
        self.circuit_threshold = int(circuit_threshold)
        self._session_used = 0
        self._session_billed = 0
        self._consecutive_failures = 0

        self.token_path = self.root / self.token_filename
        self.log_path = self.root / self.log_filename
        self.quota_path = self.root / self.quota_filename
        self.quota_log_path = self.root / self.quota_log_filename
        self.cache_dir = self.root / self.cache_subdir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self._token = token if token is not None else self._load_token()
        self._limiter = RateLimiter(max_rps=self.default_max_rps if max_rps is None else max_rps)
        self._session = session or requests.Session()
        headers = {
            "Accept": "application/json",
            "User-Agent": user_agent or self.default_user_agent,
        }
        if self._token:
            headers[self.token_header] = self._token
        self._session.headers.update(headers)

    # ----- secrets -----

    def _load_token(self) -> str:
        if self.token_path.is_file():
            token = self.token_path.read_text(encoding="utf-8").strip()
            if token:
                return token
            raise ValueError("API token file is empty")
        for name in self.token_env:
            env = (os.environ.get(name) or "").strip()
            if env:
                return env
        raise FileNotFoundError(
            f"API token file not found: {self.token_path}. "
            f"Put the key in that file (one line) or set {' / '.join(self.token_env) or 'the token env var'}."
        )

    def _redact(self, text: str) -> str:
        token = self._token
        if token and token in text:
            text = text.replace(token, "[REDACTED]")
        return text

    def _sanitize_body(self, body: Any) -> Any:
        if isinstance(body, str):
            return self._redact(body)
        if isinstance(body, dict):
            out = {}
            for k, v in body.items():
                if str(k).lower() in {"apikey", "api_key", "token", "x-api-key"}:
                    out[k] = "[REDACTED]"
                else:
                    out[k] = self._sanitize_body(v)
            return out
        if isinstance(body, list):
            return [self._sanitize_body(x) for x in body]
        return body

    def _redact_path(self, path: str) -> str:
        path = self._redact(path)
        path = re.sub(r"(/api/v1/api_keys/)[^/?#]+", r"\1[REDACTED]", path)
        return path

    # ----- quota -----

    def _read_quota(self) -> dict:
        today = msk_date()
        if self.quota_path.is_file():
            try:
                data = json.loads(self.quota_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                data = {}
        else:
            data = {}
        if data.get("date_msk") != today:
            data = {"date_msk": today, "used": 0, "tz": "Europe/Moscow"}
        return data

    def _write_quota(self, data: dict) -> None:
        atomic_write_json(self.quota_path, data, indent=2)

    def requests_used_today(self) -> int:
        return int(self._read_quota().get("used", 0))

    def remaining_daily_budget(self) -> Optional[int]:
        if self.daily_budget is None:
            return None
        return max(0, self.daily_budget - self.requests_used_today())

    def session_used(self) -> int:
        return self._session_used

    def _guard_budget(self) -> None:
        used = self.requests_used_today()
        official = self._read_quota()
        official_limit = official.get("official_limit")
        official_used = official.get("official_used")
        try:
            if official_limit is not None and official_used is not None:
                if int(official_used) >= int(official_limit):
                    raise QuotaExceeded(
                        "quota exhausted, continue tomorrow "
                        f"(official used={official_used} limit={official_limit})"
                    )
        except (TypeError, ValueError):
            pass
        if self.daily_budget is not None and used >= self.daily_budget:
            raise QuotaExceeded(
                "quota exhausted, continue tomorrow "
                f"(local used={used} budget={self.daily_budget} date_msk={msk_date()})"
            )
        if self.session_budget is not None and self._session_used >= self.session_budget:
            raise QuotaExceeded(
                "quota exhausted, continue tomorrow "
                f"(session used={self._session_used} budget={self.session_budget})"
            )

    def _increment_quota(self, counts: bool = True) -> int:
        data = self._read_quota()
        if counts:
            data["used"] = int(data.get("used", 0)) + 1
        data["date_msk"] = msk_date()
        data["tz"] = "Europe/Moscow"
        data["updated_at_msk"] = msk_now_iso()
        self._write_quota(data)
        self._session_used += 1
        if counts:
            self._session_billed += 1
        return int(data.get("used", 0))

    def _quota_log(self, rec: dict) -> None:
        rec = dict(rec)
        rec["timestamp_msk"] = msk_now_iso()
        rec["date_msk"] = msk_date()
        append_jsonl(self.quota_log_path, rec)

    def record_official_quota(
        self,
        used: Optional[int] = None,
        limit: Optional[int] = None,
        source: str = "headers",
        extra: Optional[dict] = None,
    ) -> None:
        data = self._read_quota()
        if used is not None:
            data["official_used"] = int(used)
        if limit is not None:
            data["official_limit"] = int(limit)
        remaining = None
        if data.get("official_limit") is not None and data.get("official_used") is not None:
            remaining = int(data["official_limit"]) - int(data["official_used"])
            data["official_remaining"] = remaining
        data["official_source"] = source
        data["updated_at_msk"] = msk_now_iso()
        self._write_quota(data)
        self._quota_log(
            {
                "source": source,
                "used": data.get("official_used"),
                "limit": data.get("official_limit"),
                "remaining": remaining,
                "local_used": data.get("used"),
                "local_budget": self.daily_budget,
                **(extra or {}),
            }
        )
        if remaining is not None and remaining <= 0:
            raise QuotaExceeded(
                "quota exhausted, continue tomorrow "
                f"(official used={data.get('official_used')} limit={data.get('official_limit')} source={source})"
            )

    # ----- logging / cache -----

    def _log(self, record: dict) -> None:
        record = dict(record)
        record["timestamp_msk"] = msk_now_iso()
        serialized = self._redact(json.dumps(record, ensure_ascii=False, default=str))
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(serialized + "\n")

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def _safe_headers(self, headers: dict) -> dict:
        out = {}
        for k, v in headers.items():
            lk = k.lower()
            if lk in ("x-api-key", "authorization", "cookie", "set-cookie"):
                out[k] = "[REDACTED]"
            else:
                out[k] = self._redact(str(v))
        return out

    def _extract_quota_headers(self, headers: dict) -> dict:
        interesting = {}
        for k, v in headers.items():
            lk = k.lower()
            if any(
                tok in lk
                for tok in (
                    "ratelimit",
                    "rate-limit",
                    "quota",
                    "x-limit",
                    "x-remaining",
                    "retry-after",
                    "x-daily",
                    "x-request",
                    "x-quota",
                )
            ):
                interesting[k] = v
        return interesting

    def _quota_role(self, name: str) -> Optional[str]:
        """Map a quota header to limit/remaining/used/reset. Exact names only.

        Substring "limit" also matches X-RateLimit-Reset, which then overwrites
        the real limit and makes used = limit - remaining negative.
        """
        lk = name.lower()
        exact = {
            "x-ratelimit-limit": "limit",
            "x-ratelimit-remaining": "remaining",
            "x-ratelimit-reset": "reset",
            "x-ratelimit-used": "used",
            "ratelimit-limit": "limit",
            "ratelimit-remaining": "remaining",
            "ratelimit-reset": "reset",
            "ratelimit-used": "used",
        }
        if lk in exact:
            return exact[lk]
        for prefix in ("x-ratelimit-", "ratelimit-"):
            if lk.startswith(prefix):
                suffix = lk[len(prefix):]
                if suffix in ("limit", "remaining", "reset", "used"):
                    return suffix
        if lk.endswith("-used") or lk.endswith("_used"):
            return "used"
        if lk.endswith("-remaining") or lk.endswith("_remaining"):
            return "remaining"
        return None

    def _ingest_quota_headers(self, quota_headers: dict) -> None:
        if not quota_headers:
            return
        used = limit = remaining = None
        for k, v in quota_headers.items():
            role = self._quota_role(k)
            if role is None or role == "reset":
                continue
            try:
                iv = int(float(str(v).strip()))
            except (TypeError, ValueError):
                continue
            if role == "remaining":
                remaining = iv
            elif role == "limit":
                limit = iv
            elif role == "used":
                used = iv
        if remaining is not None and limit is not None and used is None:
            used = limit - remaining
        if used is not None or limit is not None:
            try:
                self.record_official_quota(used=used, limit=limit, source="headers")
            except QuotaExceeded:
                raise

    def _read_cached(self, cache_file: Path) -> Optional[dict]:
        if not cache_file.is_file():
            return None
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None
        status = cached.get("status")
        try:
            status_i = int(status) if status is not None else None
        except (TypeError, ValueError):
            status_i = None
        if status_i in NEVER_CACHE_STATUS:
            try:
                cache_file.unlink()
            except OSError:
                pass
            return None
        return cached

    def _write_cache(self, cache_file: Path, doc: dict) -> None:
        atomic_write_json(cache_file, doc, indent=None)

    # ----- HTTP -----

    def _counts_against_quota(self, path: str, counts_against_quota: Optional[bool]) -> bool:
        if counts_against_quota is not None:
            return bool(counts_against_quota)
        bare = "/" + str(path).lstrip("/")
        return bare not in self.non_quota_paths

    def _raise_for_auth_or_quota(self, status: int, endpoint: str, body: Any) -> None:
        if status == 402:
            self._quota_log({"source": "http_402", "status": 402, "endpoint": endpoint})
            raise QuotaExceeded(f"quota exhausted, continue tomorrow (HTTP 402 for {endpoint})")
        if status == 401:
            raise AuthDenied(f"HTTP 401 for {endpoint}: authentication failed; not marking progress complete", status=401)
        if status == 403:
            msg = ""
            if isinstance(body, dict):
                msg = str(body.get("message") or body.get("error") or "")
            low = msg.lower()
            if "лимит" in low and "страниц" not in low:
                self._quota_log({"source": "http_403_quota", "status": 403, "endpoint": endpoint, "message": self._redact(msg)})
                raise QuotaExceeded(
                    "quota exhausted, continue tomorrow "
                    f"(HTTP 403 quota for {endpoint}: {self._redact(msg) or 'daily quota exceeded'})"
                )
            raise AuthDenied(
                f"HTTP 403 for {endpoint}: {self._redact(msg) or 'forbidden'}; not marking progress complete",
                status=403,
            )

    def _trip_or_count_failure(self, status: Optional[int], endpoint: str) -> None:
        if status == 429 or (status is not None and status >= 500) or status is None:
            self._consecutive_failures += 1
            if self._consecutive_failures >= self.circuit_threshold:
                raise CircuitOpen(
                    f"circuit open after {self._consecutive_failures} consecutive 429/5xx "
                    f"(last status={status} endpoint={endpoint}); save progress and retry later",
                    status=status or 0,
                )
        else:
            self._consecutive_failures = 0

    def get(
        self,
        path: str,
        params: Params = None,
        use_cache: bool = True,
        max_retries: int = 4,
        timeout: Optional[float] = None,
        counts_against_quota: Optional[bool] = None,
        cache_errors: bool = True,
    ) -> dict:
        path = "/" + str(path).lstrip("/")
        if isinstance(params, dict):
            params = {k: v for k, v in params.items() if v is not None}
        endpoint = self._redact_path(path)
        key = cache_key("GET", endpoint, params)
        cache_file = self._cache_path(key)
        timeout = self.timeout if timeout is None else timeout
        counts = self._counts_against_quota(path, counts_against_quota)
        params_log = params if not isinstance(params, dict) else dict(params)

        if use_cache:
            cached = self._read_cached(cache_file)
            if cached is not None:
                self._log(
                    {
                        "endpoint": endpoint,
                        "method": "GET",
                        "params": params_log,
                        "status": cached.get("status"),
                        "cached": True,
                        "cache_key": key,
                        "quota_headers": cached.get("quota_headers") or {},
                    }
                )
                return {
                    "status": cached.get("status"),
                    "headers": cached.get("headers") or {},
                    "quota_headers": cached.get("quota_headers") or {},
                    "body": cached.get("body"),
                    "cached": True,
                    "cache_key": key,
                    "url_path": endpoint,
                }

        self._guard_budget()

        last_error: Optional[Exception] = None
        for attempt in range(max_retries + 1):
            self._limiter.wait()
            url = self.base_url + path
            t0 = time.monotonic()
            try:
                resp = self._session.get(url, params=params or None, timeout=timeout)
            except requests.RequestException as exc:
                last_error = exc
                self._log(
                    {
                        "endpoint": endpoint,
                        "method": "GET",
                        "params": params_log,
                        "status": None,
                        "cached": False,
                        "error": self._redact(type(exc).__name__),
                        "attempt": attempt,
                    }
                )
                try:
                    self._trip_or_count_failure(None, endpoint)
                except CircuitOpen:
                    raise
                if attempt >= max_retries:
                    raise
                time.sleep(min(2 ** attempt, 16))
                continue

            elapsed_ms = int((time.monotonic() - t0) * 1000)
            used = self._increment_quota(counts)
            headers = self._safe_headers(dict(resp.headers))
            quota_headers = self._extract_quota_headers(headers)
            ctype = (resp.headers.get("Content-Type") or "").lower()
            text = resp.text
            if "application/json" in ctype or (text and text.lstrip()[:1] in "{["):
                try:
                    body: Any = resp.json()
                except ValueError:
                    body = text
            else:
                body = text
            body = self._sanitize_body(body)

            self._log(
                {
                    "endpoint": endpoint,
                    "method": "GET",
                    "params": params_log,
                    "status": resp.status_code,
                    "cached": False,
                    "cache_key": key,
                    "elapsed_ms": elapsed_ms,
                    "quota_headers": quota_headers,
                    "daily_used": used,
                    "daily_budget": self.daily_budget,
                    "session_used": self._session_used,
                    "bytes": len(resp.content or b""),
                    "attempt": attempt,
                    "counts_against_quota": counts,
                }
            )

            if should_cache_status(resp.status_code) and (
                cache_errors or 200 <= resp.status_code < 300
            ):
                self._write_cache(
                    cache_file,
                    {
                        "endpoint": endpoint,
                        "params": params_log,
                        "status": resp.status_code,
                        "headers": headers,
                        "quota_headers": quota_headers,
                        "body": body,
                        "fetched_at_msk": msk_now_iso(),
                        "cache_key": key,
                    },
                )

            is_retryable = resp.status_code == 429 or resp.status_code >= 500
            if is_retryable:
                try:
                    self._trip_or_count_failure(resp.status_code, endpoint)
                except CircuitOpen:
                    raise
                if attempt >= max_retries:
                    # A 429 that survives retries may be a daily quota — treat as such
                    # when quota headers say so, otherwise raise ApiError.
                    if resp.status_code == 429:
                        try:
                            self._ingest_quota_headers(quota_headers)
                        except QuotaExceeded:
                            raise
                        remaining_h = None
                        for k, v in quota_headers.items():
                            if "remaining" in k.lower():
                                try:
                                    remaining_h = int(float(str(v).strip()))
                                except (TypeError, ValueError):
                                    pass
                        if remaining_h == 0:
                            raise QuotaExceeded(
                                f"quota exhausted, continue tomorrow (HTTP 429 remaining=0 for {endpoint})"
                            )
                    raise ApiError(
                        resp.status_code,
                        endpoint,
                        body=body,
                        message=f"Giving up after {attempt + 1} attempts: HTTP {resp.status_code}",
                    )
                delay = parse_retry_after(resp.headers.get("Retry-After"))
                if delay is None:
                    delay = min(2 ** attempt, 16)
                time.sleep(max(float(delay), 0.2))
                continue

            self._consecutive_failures = 0
            try:
                self._ingest_quota_headers(quota_headers)
            except QuotaExceeded:
                raise
            self._raise_for_auth_or_quota(resp.status_code, endpoint, body)

            return {
                "status": resp.status_code,
                "headers": headers,
                "quota_headers": quota_headers,
                "body": body,
                "cached": False,
                "cache_key": key,
                "url_path": endpoint,
                "daily_used": used,
                "elapsed_ms": elapsed_ms,
                "counts_against_quota": counts,
            }

        if last_error:
            raise last_error
        raise ApiError(0, endpoint, message="exhausted retries")


# Re-export timezone helper so existing `from kp_client import` style still works
# after wrappers import this module.
_msk_now = msk_now
_msk_date = msk_date
