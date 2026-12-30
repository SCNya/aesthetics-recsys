#!/usr/bin/env python3
"""Resumable client for the PoiskKino API (https://api.poiskkino.dev).

Auth: header X-API-KEY from env POISKKINO_API_KEY (optional fallback file
`.pk_token`). The key is never logged or printed. Raw responses are cached
under raw/poiskkino_cache/. Daily quota is tracked by Europe/Moscow date in
quota_state_poiskkino.json. GET /v1.5/token is documented as not consuming
the daily limit and is not counted locally.

Default rate limit is 4 req/s. Default daily guard is 180 of the known
free-tier 200/day (this is a small, documented cap, unlike the unofficial
Kinopoisk API whose live limit we will learn from 402/headers). KP_ROOT
is honoured for the project root.
"""
from __future__ import annotations

import hmac
import hashlib
import json
import os
import re
import secrets
from pathlib import Path
from typing import Any, Optional, Union

from http_client import (
    ApiError,
    AuthDenied,
    BaseHttpClient,
    CircuitOpen,
    NEVER_CACHE_STATUS,
    PKApiError,
    Params,
    QuotaExceeded,
    RateLimiter,
    cache_key,
    parse_retry_after,
    purge_uncacheable,
    should_cache_status,
)
from collect_utils import msk_date as _msk_date, msk_now as _msk_now, resolve_project_root

DEFAULT_ROOT = resolve_project_root()
DEFAULT_BASE = "https://api.poiskkino.dev"
DEFAULT_DAILY_BUDGET = 180  # free tier is 200/day; leave headroom
DEFAULT_MAX_RPS = 4.0
TOKEN_HEADER = "X-API-KEY"
TOKEN_ENV = "POISKKINO_API_KEY"
NON_QUOTA_PATHS = frozenset({"/v1.5/token"})

_USER_ID_RE = re.compile(
    r"(?:kinopoisk\.ru/(?:user|profile)/|users?/)(\d+)", re.IGNORECASE
)


class PKClient(BaseHttpClient):
    token_header = TOKEN_HEADER
    token_env = (TOKEN_ENV,)
    token_filename = ".pk_token"
    log_filename = "api_log_poiskkino.jsonl"
    quota_filename = "quota_state_poiskkino.json"
    quota_log_filename = "quota_log_poiskkino.jsonl"
    cache_subdir = "dataset/raw/poiskkino_cache"
    default_max_rps = DEFAULT_MAX_RPS
    default_daily_budget = DEFAULT_DAILY_BUDGET
    default_user_agent = "AestheticsRecsysCollector/1.0 (PoiskKino API; personal non-commercial film-dataset research)"
    non_quota_paths = NON_QUOTA_PATHS

    def __init__(
        self,
        root: Path | str = None,
        daily_budget: int = DEFAULT_DAILY_BUDGET,
        max_rps: float = DEFAULT_MAX_RPS,
        timeout: float = 30.0,
        base_url: str = DEFAULT_BASE,
        session_budget: Optional[int] = None,
        token: Optional[str] = None,
        circuit_threshold: int = 5,
        session=None,
    ):
        super().__init__(
            root=root or DEFAULT_ROOT,
            daily_budget=daily_budget,
            max_rps=max_rps,
            timeout=timeout,
            base_url=base_url,
            session_budget=session_budget,
            token=token,
            circuit_threshold=circuit_threshold,
            session=session,
        )
        self.salt_path = self.root / ".salt"
        self._salt = self._load_or_create_salt()

    def _load_token(self) -> str:
        env = os.environ.get(TOKEN_ENV, "").strip()
        if env:
            return env
        if not self.token_path.is_file():
            raise FileNotFoundError(
                f"API key not found in ${TOKEN_ENV} or {self.token_path}"
            )
        token = self.token_path.read_text(encoding="utf-8").strip()
        if not token:
            raise ValueError("API token file is empty")
        return token

    def _load_or_create_salt(self) -> bytes:
        if not self.salt_path.exists():
            salt_hex = secrets.token_hex(32)
            fd = os.open(self.salt_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                os.write(fd, salt_hex.encode("ascii") + b"\n")
            finally:
                os.close(fd)
            os.chmod(self.salt_path, 0o600)
        else:
            os.chmod(self.salt_path, 0o600)
        text = self.salt_path.read_text(encoding="utf-8").strip()
        try:
            return bytes.fromhex(text)
        except ValueError:
            return text.encode("utf-8")

    def hash_author(
        self,
        author_id: Any = None,
        author_name: Optional[str] = None,
        profile_url: Optional[str] = None,
    ) -> Optional[str]:
        """HMAC-SHA256 of a stable author key. Prefer numeric authorId."""
        ident: Optional[str] = None
        if author_id is not None and str(author_id).strip() not in ("", "None", "null"):
            ident = f"id:{str(author_id).strip()}"
        elif profile_url:
            m = _USER_ID_RE.search(str(profile_url))
            if m:
                ident = f"id:{m.group(1)}"
        if ident is None and author_name and str(author_name).strip():
            ident = f"name:{str(author_name).strip()}"
        if ident is None:
            return None
        digest = hmac.new(self._salt, ident.encode("utf-8"), hashlib.sha256)
        return digest.hexdigest()

    def remaining_daily_budget(self) -> int:
        if self.daily_budget is None:
            return 10**9
        return max(0, self.daily_budget - self.requests_used_today())

    def token_info(self, use_cache: bool = False) -> dict:
        """Current daily quota. Documented as not spending the limit."""
        return self.get("/v1.5/token", use_cache=use_cache, max_retries=2, counts_against_quota=False)

    def search_movies(self, query: str, page: int = 1, limit: int = 10, **kwargs) -> dict:
        params = {"query": query, "page": page, "limit": limit}
        return self.get("/v1.5/movie/search", params=params, **kwargs)

    def list_movies(self, params: Params = None, **kwargs) -> dict:
        return self.get("/v1.5/movie", params=params, **kwargs)

    def get_movie(self, movie_id: int, **kwargs) -> dict:
        return self.get(f"/v1.5/movie/{int(movie_id)}", **kwargs)

    def list_reviews(self, params: Params = None, timeout: Optional[float] = None, **kwargs) -> dict:
        """Reviews live on the v1.4 path (not listed in current v1.5 OpenAPI)."""
        return self.get("/v1.4/review", params=params, timeout=timeout, **kwargs)


def parse_user_rating(value: Any) -> Optional[float]:
    """Return a 1–10 rating, or None if missing / out of range / junk."""
    if value is None or value == "":
        return None
    try:
        num = float(str(value).replace(",", ".").strip())
    except (TypeError, ValueError):
        return None
    if num <= 0 or num > 10:
        return None
    return num


REVIEW_SELECT_FIELDS_ALLOWED = (
    "id",
    "movieId",
    "title",
    "type",
    "review",
    "date",
    "author",
    "authorId",
    "updatedAt",
    "createdAt",
)

REVIEW_METADATA_FIELDS = (
    "review_id",
    "movieId",
    "authorId_hash",
    "userRating",
    "date",
    "type",
)


def parse_review_metadata(doc: dict, hash_author) -> dict:
    """Keep only the fields required for the ratings matrix and pairs."""
    raw_aid = doc.get("authorId")
    raw_rating = doc.get("userRating")
    return {
        "review_id": doc.get("id"),
        "movieId": doc.get("movieId"),
        "authorId_hash": hash_author(author_id=raw_aid, author_name=doc.get("author")),
        "userRating": parse_user_rating(raw_rating),
        "userRating_raw": raw_rating,
        "date": doc.get("date"),
        "type": doc.get("type"),
    }


def review_text_is_informative(doc: dict, min_chars: int = 200) -> bool:
    text = (doc.get("review") or "").strip()
    return len(text) >= min_chars


def should_store_review_text(
    doc: dict,
    *,
    already_kept: int,
    cap_per_film: int = 50,
    positive_label: str = "Позитивный",
    min_chars: int = 200,
) -> bool:
    if already_kept >= cap_per_film:
        return False
    if doc.get("type") != positive_label:
        return False
    return review_text_is_informative(doc, min_chars=min_chars)
