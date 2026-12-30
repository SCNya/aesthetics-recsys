#!/usr/bin/env python3
"""Resumable client for https://kinopoiskapiunofficial.tech

Never logs or prints the API token. Raw responses are cached under dataset/raw/api_cache/
so identical requests are not repeated. Daily quota is tracked by Europe/Moscow date.

Local daily_budget defaults to None (no internal cap) so a 1000-item batch is
not stopped early. The run stops on a live API 402/429 quota or official
headers/endpoint. Pass daily_budget=... only as an optional safety cap.
"""
from __future__ import annotations

import hmac
import hashlib
import json
import os
import re
import secrets
from pathlib import Path
from typing import Any, Optional

from http_client import (
    ApiError,
    AuthDenied,
    BaseHttpClient,
    CircuitOpen,
    DOCUMENTED_UNOFFICIAL_DAILY,
    KPApiError,
    NEVER_CACHE_STATUS,
    QuotaExceeded,
    RateLimiter,
    cache_key,
    parse_retry_after,
    purge_uncacheable,
    should_cache_status,
)
from collect_utils import msk_date as _msk_date, msk_now as _msk_now, resolve_project_root

DEFAULT_ROOT = resolve_project_root()
DEFAULT_BASE = "https://kinopoiskapiunofficial.tech"
# No local cap by default. The documented official daily cap is 1,000,000;
# the first large run is meant to show whether the live limit is 500 or 1M.
DEFAULT_DAILY_BUDGET: Optional[int] = None
DEFAULT_MAX_RPS = 5.0
TOKEN_HEADER = "X-API-KEY"

_USER_ID_RE = re.compile(
    r"(?:kinopoisk\.ru/(?:user|profile)/|users?/)(\d+)", re.IGNORECASE
)


class KPClient(BaseHttpClient):
    token_header = TOKEN_HEADER
    token_env = ("KP_TOKEN", "KINOPOISK_UNOFFICIAL_API_KEY")
    token_filename = ".kp_token"
    log_filename = "api_log.jsonl"
    quota_filename = "quota_state.json"
    quota_log_filename = "quota_log.jsonl"
    cache_subdir = "dataset/raw/api_cache"
    default_max_rps = DEFAULT_MAX_RPS
    default_daily_budget = DEFAULT_DAILY_BUDGET
    default_user_agent = "AestheticsRecsysCollector/1.0 (Kinopoisk unofficial API; personal non-commercial film-dataset research)"

    def __init__(
        self,
        root: Path | str = None,
        daily_budget: Optional[int] = DEFAULT_DAILY_BUDGET,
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
        dataset_salt = self.root / "dataset" / "author_hash_salt.txt"
        self.salt_path = dataset_salt if dataset_salt.is_file() else self.root / ".salt"
        self._salt = self._load_or_create_salt()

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
        """HMAC-SHA256 of a stable author key. Prefer numeric id, then URL id, then name."""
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

    def get_reviews(self, film_id: int, page: int = 1, order: Optional[str] = "DATE_DESC") -> dict:
        return self.get(
            f"/api/v2.2/films/{int(film_id)}/reviews",
            params={"page": page, "order": order},
        )

    def search_by_keyword(self, keyword: str, page: int = 1) -> dict:
        return self.get(
            "/api/v2.1/films/search-by-keyword",
            params={"keyword": keyword, "page": page},
        )

    def search_films(
        self,
        keyword: Optional[str] = None,
        year_from: Optional[int] = None,
        year_to: Optional[int] = None,
        page: int = 1,
        **extra: Any,
    ) -> dict:
        params = {
            "keyword": keyword,
            "yearFrom": year_from,
            "yearTo": year_to,
            "page": page,
        }
        params.update(extra)
        return self.get("/api/v2.2/films", params=params)

    def get_film(self, film_id: int) -> dict:
        return self.get(f"/api/v2.2/films/{int(film_id)}")

    def get_api_key_info(self, use_cache: bool = False) -> dict:
        """Quota info. The key is placed in the path by the official API; logs redact it."""
        rec = self.get(f"/api/v1/api_keys/{self._token}", use_cache=use_cache)
        body = rec.get("body") if isinstance(rec.get("body"), dict) else {}
        used = body.get("used") or body.get("requestsUsed") or (body.get("dailyQuota") or {}).get("used")
        limit = (
            body.get("limit")
            or body.get("dailyQuotaValue")
            or (body.get("dailyQuota") or {}).get("value")
            or (body.get("dailyQuota") or {}).get("limit")
            or body.get("dailyLimit")
        )
        # Some payloads nest dailyQuota as {used, value}.
        dq = body.get("dailyQuota")
        if isinstance(dq, dict):
            used = dq.get("used") if used is None else used
            limit = dq.get("value") or dq.get("limit") or limit
        if used is not None or limit is not None:
            try:
                self.record_official_quota(
                    used=int(used) if used is not None else None,
                    limit=int(limit) if limit is not None else None,
                    source="quota_endpoint",
                    extra={"endpoint": "/api/v1/api_keys/[REDACTED]"},
                )
            except QuotaExceeded:
                raise
        return rec

    def search_match(
        self,
        title: str,
        year: Optional[int] = None,
        year_slack: int = 1,
        page: int = 1,
    ) -> dict:
        """Title search with an optional ±year_slack window (recommended default 1)."""
        year_from = year_to = None
        if year is not None:
            slack = max(int(year_slack), 0)
            year_from = int(year) - slack
            year_to = int(year) + slack
        return self.search_films(
            keyword=title, year_from=year_from, year_to=year_to, page=page
        )

    @staticmethod
    def _review_list(body: Any) -> list:
        if not isinstance(body, dict):
            return []
        for key in ("items", "reviews", "itemsList"):
            val = body.get(key)
            if isinstance(val, list):
                return val
        return []

    @staticmethod
    def pagination(body: Any) -> dict:
        if not isinstance(body, dict):
            return {}
        page_info = body.get("pageInfo") or {}
        items = KPClient._review_list(body)
        films = body.get("films") if isinstance(body.get("films"), list) else None
        result = {
            "total": body.get("total")
            if body.get("total") is not None
            else body.get("reviewAllCount")
            if body.get("reviewAllCount") is not None
            else page_info.get("totalCount"),
            "totalPages": body.get("totalPages")
            if body.get("totalPages") is not None
            else body.get("pagesCount")
            if body.get("pagesCount") is not None
            else page_info.get("pageCount"),
            "totalPositiveReviews": body.get("totalPositiveReviews")
            if body.get("totalPositiveReviews") is not None
            else body.get("reviewPositiveCount"),
            "totalNegativeReviews": body.get("totalNegativeReviews")
            if body.get("totalNegativeReviews") is not None
            else body.get("reviewNegativeCount"),
            "totalNeutralReviews": body.get("totalNeutralReviews")
            if body.get("totalNeutralReviews") is not None
            else body.get("reviewNeutralCount"),
            "page": body.get("page") or page_info.get("currentPage"),
            "pageSizeDeclared": page_info.get("pageSize"),
            "pageSizeActual": len(items)
            if items
            else (len(films) if films is not None else None),
            "searchFilmsCountResult": body.get("searchFilmsCountResult"),
        }
        return result

    def parse_review_rows(self, movie_id: int, body: Any) -> list[dict]:
        """Normalize review objects into dataset rows."""
        rows = []
        for item in self._review_list(body):
            if not isinstance(item, dict):
                continue
            author_info = item.get("authorInfo") or {}
            if not isinstance(author_info, dict):
                author_info = {}
            author_id = (
                item.get("authorId")
                or item.get("userId")
                or item.get("kinopoiskUserId")
                or author_info.get("kinopoiskId")
                or author_info.get("userId")
                or author_info.get("id")
            )
            author_name = (
                item.get("author")
                or item.get("reviewAutor")
                or item.get("reviewAuthor")
                or author_info.get("name")
                or author_info.get("userName")
            )
            profile_url = (
                item.get("profileUrl")
                or author_info.get("profileUrl")
                or author_info.get("webUrl")
            )
            rating = None
            for key in (
                "userRating",
                "rating",
                "grade",
                "grade10",
                "filmRating",
                "authorRating",
                "kinopoiskRating",
            ):
                if item.get(key) is not None:
                    rating = item.get(key)
                    break
            likes = item.get("likes")
            if likes is None:
                likes = item.get("positiveRating")
            if likes is None:
                likes = item.get("userPositiveRating")
            dislikes = item.get("dislikes")
            if dislikes is None:
                dislikes = item.get("negativeRating")
            if dislikes is None:
                dislikes = item.get("userNegativeRating")
            rows.append(
                {
                    "movieId": movie_id,
                    "authorId_hash": self.hash_author(
                        author_id=author_id,
                        author_name=author_name,
                        profile_url=profile_url,
                    ),
                    "date": item.get("date") or item.get("reviewData") or item.get("createdAt"),
                    "sentiment": item.get("type") or item.get("reviewType") or item.get("sentiment"),
                    "rating": rating,
                    "title": item.get("title") if item.get("title") is not None else item.get("reviewTitle"),
                    "text": item.get("description")
                    or item.get("reviewDescription")
                    or item.get("content")
                    or item.get("text"),
                    "_reviewKinopoiskId": item.get("kinopoiskId") or item.get("reviewId"),
                    "_author_name": author_name,
                    "_author_id_raw": author_id,
                    "_likes": likes,
                    "_dislikes": dislikes,
                }
            )
        return rows


if __name__ == "__main__":
    client = KPClient()
    print(
        json.dumps(
            {
                "date_msk": _msk_date(),
                "used_today": client.requests_used_today(),
                "remaining_daily_budget": client.remaining_daily_budget(),
                "daily_budget": client.daily_budget,
                "documented_official_daily": DOCUMENTED_UNOFFICIAL_DAILY,
                "cache_dir": str(client.cache_dir),
                "log_path": str(client.log_path),
                "quota_log_path": str(client.quota_log_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
