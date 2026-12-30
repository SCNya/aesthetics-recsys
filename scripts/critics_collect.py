#!/usr/bin/env python3
"""Collect Russian critic reviews for the Kion catalog (Seance, Afisha Daily, BRFRD).

Independent of the Kinopoisk unofficial-API collector. Same worklist and
row_no order, separate cache, state and outputs.

Stages (resumable subcommands):

  index   download robots.txt + sitemaps, build local URL indexes (cached)
  match   worklist rows -> candidate URLs / BRFRD fragments (no HTML fetch)
  fetch   download matched review pages (HTML cache, 404 cache, no refetch)
  build   parse cached HTML + BRFRD, write critic_reviews.parquet

Sources (critic reviews only — no news, interviews, or user reviews):

  * seance.ru first (film index + review articles)
  * daily.afisha.ru, rubric «Кино» only (never www.afisha.ru)
  * BRFRD#1 fragments already on disk (no page fetch from BRFRD URLs)

Network: 1 request per 2–3 s per site; sites may run in parallel. Honest UA.
Access is gated by our own per-site allowlist and rate limits, not by
robots.txt. robots.txt is fetched with a 24h TTL and logged as advisory
only; a robots failure is never treated as allow-all or as a block.
A Sber ID / login wall is recorded as a blocker and is never followed.
Ctrl+C finishes the current row, writes state atomically and exits.
Already-cached 200/404/blocker responses are never re-requested.
401/402/403 are not cached. After N consecutive 429/5xx the site circuit
opens and the run exits cleanly, honoring Retry-After.

Usage:

  /workspace/kp/venv/bin/python /workspace/kp/scripts/critics_collect.py index \
      --out /workspace/kp/raw/critics_collect

  /workspace/kp/venv/bin/python /workspace/kp/scripts/critics_collect.py match \
      --start 1 --end 100 --out /workspace/kp/raw/critics_collect

  /workspace/kp/venv/bin/python /workspace/kp/scripts/critics_collect.py fetch \
      --start 1 --end 100 --out /workspace/kp/raw/critics_collect

  /workspace/kp/venv/bin/python /workspace/kp/scripts/critics_collect.py build \
      --start 1 --end 100 --out /workspace/kp/raw/critics_collect
"""
from __future__ import annotations

import os

import argparse
import csv
import hashlib
import json
import random
import re
import signal
import sys
import threading
import time
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date, datetime
from html import unescape
from pathlib import Path
from typing import Any, Optional
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlparse, urlunparse
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

import pandas as pd
from bs4 import BeautifulSoup

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
_ROOT_DIR = _SCRIPT_DIR.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))
from kion_titles import clean_kion_title
from collect_utils import (
    CircuitOpen,
    CollectStop,
    GracefulStop,
    append_jsonl,
    atomic_write_dataframe,
    atomic_write_json,
    atomic_write_text,
    install_signal_handlers,
    msk_now,
    msk_now_iso,
    normalize_title,
    resolve_project_root,
    year_to_int,
)
from http_client import parse_retry_after, should_cache_status
from site_policy import DEFAULT_USER_AGENT, ROBOTS_TTL, policy_for, url_allowed_by_policy
from critic_disposition import ACCEPT, JUDGE, REJECT, local_reason, queue_disposition

ROOT = resolve_project_root()
DEFAULT_WORKLIST = ROOT / "dataset" / "kion" / "worklist.csv"
DEFAULT_OUT = ROOT / "dataset" / "raw" / "critics_collect"
DEFAULT_CACHE = ROOT / "dataset" / "raw" / "critics"
DEFAULT_BRFRD = ROOT / "dataset" / "raw" / "ext_datasets" / "brfrd_ipa"
MSK = ZoneInfo("Europe/Moscow")

UA = DEFAULT_USER_AGENT
DEFAULT_INTERVAL = 2.5
INTERVAL_JITTER = 0.4
TIMEOUT = 25
MAX_RETRIES = 4
CIRCUIT_THRESHOLD = 5
YEAR_TOL = 1
DEFAULT_BATCH = 100
WORKLIST_COLUMNS = ["row_no", "item_id", "title", "original_title", "year", "type"]

SEANCE_HOST = "seance.ru"
DAILY_HOST = "daily.afisha.ru"
SEANCE_BASE = "https://seance.ru"
DAILY_BASE = "https://daily.afisha.ru"

SUFFIX_RE = re.compile(
    r"\s*\((?:"
    r"с\s+тифлокомментарием.*?|"
    r"жестовым языком|"
    r"с русскими субтитрами|"
    r"без цензуры|"
    r"sign language|"
    r"with audio description.*?"
    r")\)\s*$",
    flags=re.IGNORECASE | re.DOTALL,
)
PREFIX_RE = re.compile(r"^\[4[kк]\]\s*", flags=re.IGNORECASE)
PUNCT_RE = re.compile(r"[^\w\s]+", flags=re.UNICODE)
SPACE_RE = re.compile(r"\s+")
YEAR_RE = re.compile(r"(?:19[2-9]\d|20[0-2]\d)")
QUOTE_RE = re.compile(r"«([^»]{2,80})»|„([^“]{2,80})“|“([^”]{2,80})”|\"([^\"]{2,80})\"")

TR_BASE = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e",
    "ж": "zh", "з": "z", "и": "i", "й": "j", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "h", "ц": "c", "ч": "ch", "ш": "sh", "щ": "sch",
    "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
}
TR_ALTS = (
    {"й": "y", "х": "kh", "ц": "ts", "щ": "shch", "ю": "iu", "я": "ia", "ё": "yo"},
    {"й": "i", "х": "kh", "ц": "ts", "щ": "shh", "ю": "ju", "я": "ja", "ё": "jo"},
    {"й": "y", "х": "h", "ц": "ts", "щ": "sch", "ю": "yu", "я": "ya", "ё": "e"},
    {"й": "y", "х": "kh", "ц": "cz", "щ": "sch", "ю": "yu", "я": "ya"},
)

SEANCE_EXCLUDE_TITLE = re.compile(
    r"(^опрос\s*:|хроника кино|беседует|интервью|"
    r"подготовлено редакцией|главный кинообраз|самый переоценённый)",
    flags=re.IGNORECASE,
)
SEANCE_EXCLUDE_PATH = re.compile(
    r"/opros-|[-_/]intervyu(?:/|$)|[-_/]interview(?:/|$)|интервью|/esse/|/portrait/|/festivali/|/xronika/",
    flags=re.IGNORECASE,
)
SEANCE_INCLUDE_PATH = re.compile(r"/blog/reviews/|/tags/reviews", flags=re.IGNORECASE)

DAILY_EXCLUDE = re.compile(
    r"(интервью|беседуем|поговорили|трейлер|новост|"
    r"подборка|что пишут пользовател|фактов о|"
    r"лонг-?лист|касс[ае]|прокат|"
    r"что смотреть|кинорасписание|новинки на\s+okko|"
    r"\d+\s+(неочевидных|новых|лучших|главных)\s+фильм)",
    flags=re.IGNORECASE,
)
DAILY_INCLUDE = re.compile(r"(реценз|разбор фильм|о фильме «)", flags=re.IGNORECASE)


class GracefulStop(Exception):
    """Raised after SIGINT/SIGTERM so the current row can be saved."""


def msk_now() -> datetime:
    return datetime.now(MSK)


def msk_now_iso() -> str:
    return msk_now().isoformat(timespec="seconds")


def install_signal_handlers(flag: dict) -> None:
    def handler(signum, _frame):
        flag["stop"] = True
        flag["signum"] = signum

    signal.signal(signal.SIGINT, handler)
    signal.signal(signal.SIGTERM, handler)


def atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding=encoding)
    tmp.replace(path)


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n")


def atomic_write_dataframe(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    if path.suffix == ".csv":
        frame.to_csv(tmp, index=False)
    elif path.suffix == ".parquet":
        frame.to_parquet(tmp, index=False)
    else:
        raise ValueError(f"unsupported table suffix: {path.suffix}")
    tmp.replace(path)


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def year_to_int(v) -> Optional[int]:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    try:
        y = int(float(v))
    except (TypeError, ValueError):
        return None
    if 1870 <= y <= 2030:
        return y
    return None


def year_compatible(a: Optional[int], b: Optional[int], tol: int = YEAR_TOL) -> bool:
    if a is None or b is None:
        return False
    return abs(int(a) - int(b)) <= tol


TITLE_CLEANUP = True  # default on; --no-title-cleanup is debug-only


def strip_kion_suffix(title: str) -> str:
    """Strip catalog suffixes; keep the raw title in outputs, use this for matching."""
    if not TITLE_CLEANUP:
        return (title or "").strip()
    return clean_kion_title(title).cleaned_query


def normalize_title(s) -> str:
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return ""
    s = str(s).strip()
    if not s or s.lower() in {"nan", "none"}:
        return ""
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("ё", "е").replace("Ё", "е").lower()
    s = PUNCT_RE.sub(" ", s)
    s = SPACE_RE.sub(" ", s).strip()
    return s


def display_title(row: dict) -> str:
    return strip_kion_suffix(row.get("title") or "")


def display_original(row: dict) -> str:
    return strip_kion_suffix(row.get("original_title") or "")

def translit(text: str, extra: Optional[dict] = None) -> str:
    table = dict(TR_BASE)
    if extra:
        table.update(extra)
    out = []
    for ch in text.lower().replace("ё", "е"):
        out.append(table.get(ch, ch))
    return "".join(out)


def slug_norm(s: str) -> str:
    s = unescape(str(s)).lower().replace("ё", "е")
    s = s.replace("_", "-")
    s = re.sub(r"[^0-9a-zа-я]+", "-", s)
    s = re.sub(r"-+", "-", s).strip("-")
    s = s.replace("kh", "h").replace("shch", "sch").replace("iy", "ij").replace("yy", "y")
    s = s.replace("yu", "ju").replace("ya", "ja").replace("yo", "jo")
    return s


# Dropped from slugs in any position so "The Hobbit: An Unexpected Journey"
# also yields "hobbit-unexpected-journey" (how Seance often writes English titles).
SLUG_ARTICLES = {
    "the", "a", "an", "le", "la", "les", "el", "il", "lo", "gli",
    "der", "die", "das", "un", "une", "los", "las",
}


def title_slugs(title: str) -> set[str]:
    t = normalize_title(strip_kion_suffix(title))
    if not t:
        return set()
    raw = "-".join(t.split())
    out = {slug_norm(raw), slug_norm(translit(t))}
    for extra in TR_ALTS:
        out.add(slug_norm(translit(t, extra)))
    for pref in ("the ", "a ", "an "):
        if t.startswith(pref):
            out |= title_slugs(t[len(pref):])
    for s in list(out):
        parts = [p for p in s.split("-") if p and p not in SLUG_ARTICLES]
        if parts:
            out.add("-".join(parts))
    return {x for x in out if x}


def all_title_slugs(title: str, original: str) -> set[str]:
    return title_slugs(title) | title_slugs(original)


def canonical_url(url: str) -> str:
    url = (url or "").strip()
    if not url:
        return url
    if url.startswith("//"):
        url = "https:" + url
    p = urlparse(url)
    scheme = p.scheme or "https"
    netloc = p.netloc.lower()
    if netloc.startswith("www."):
        netloc = netloc[4:]
    path = p.path or "/"
    return urlunparse((scheme, netloc, path, "", "", ""))


def url_hash(url: str) -> str:
    return hashlib.sha256(canonical_url(url).encode("utf-8")).hexdigest()[:16]


def site_of(url: str) -> Optional[str]:
    host = urlparse(canonical_url(url)).netloc.lower()
    if host == SEANCE_HOST or host.endswith("." + SEANCE_HOST):
        return "seance"
    if host == DAILY_HOST or host.endswith("." + DAILY_HOST):
        return "afisha_daily"
    return None


def extract_quoted(text: str) -> list[str]:
    out = []
    for m in QUOTE_RE.finditer(text or ""):
        q = next((g for g in m.groups() if g), None)
        if q:
            n = normalize_title(q)
            if n:
                out.append(n)
    return out


def years_in_url(url: str) -> list[int]:
    return sorted({int(y) for y in YEAR_RE.findall(url or "")})


def unique_film_year_in_url(url: str) -> Optional[int]:
    years = years_in_url(url)
    return years[0] if len(years) == 1 else None


def is_distinctive_quote(normed: str) -> bool:
    """Short or single-token titles are too ambiguous even with a year."""
    if not normed:
        return False
    tokens = normed.split()
    return len(tokens) >= 2 or len(normed) >= 10


def word_count(text: str) -> int:
    return len((text or "").split())


def looks_like_login_wall(url: str, status: Optional[int], body: str, content_type: str = "") -> bool:
    if not body:
        return False
    low = body[:8000].lower()
    if "один момент..." in low or "<title>один момент..." in low:
        return True
    if "autologin_html" in low and "id.sber.ru/csafront/oidc/authorize" in low:
        # A full Daily article may preload the Sber SDK; the wall page is tiny.
        if len(body) < 8000 and "materialtitle" not in low and "material_author" not in low:
            return True
        if "<title>один момент" in low:
            return True
    return False


def parse_iso_date(value: Any) -> Optional[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    s = str(value).strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(s).date().isoformat()
    except ValueError:
        pass
    for fmt in ("%Y-%m-%d", "%d / %m / %Y", "%d.%m.%Y"):
        try:
            return datetime.strptime(s[:10] if fmt == "%Y-%m-%d" else s, fmt).date().isoformat()
        except ValueError:
            continue
    m = re.search(r"(20\d{2}|19\d{2})[-/.](\d{1,2})[-/.](\d{1,2})", s)
    if m:
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3))).isoformat()
        except ValueError:
            return None
    m = re.search(r"(\d{1,2})\s*/\s*(\d{1,2})\s*/\s*(20\d{2}|19\d{2})", s)
    if m:
        try:
            return date(int(m.group(3)), int(m.group(2)), int(m.group(1))).isoformat()
        except ValueError:
            return None
    return None


def load_worklist(path: Path = DEFAULT_WORKLIST) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"worklist not found: {path}")
    frame = pd.read_csv(path, dtype={"title": str, "original_title": str, "type": str})
    missing = [c for c in WORKLIST_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"worklist is missing columns: {missing}")
    frame["row_no"] = frame["row_no"].astype(int)
    frame["item_id"] = frame["item_id"].astype(int)
    frame["title"] = frame["title"].fillna("")
    frame["original_title"] = frame["original_title"].fillna("")
    frame["year"] = frame["year"].apply(year_to_int)
    if frame["row_no"].tolist() != list(range(1, len(frame) + 1)):
        raise ValueError("worklist row_no must be 1..N in file order with no gaps")
    return frame


def select_batch(
    n_rows: int,
    completed: set[int],
    batch_size: int,
    start: Optional[int] = None,
    end: Optional[int] = None,
) -> list[int]:
    if n_rows < 0:
        raise ValueError("n_rows must be >= 0")
    if batch_size <= 0:
        raise ValueError("--batch-size must be a positive integer")
    if start is not None or end is not None:
        lo = 1 if start is None else int(start)
        hi = n_rows if end is None else int(end)
        if lo < 1 or hi < 1:
            raise ValueError("--start/--end must be 1-based and >= 1")
        if lo > hi:
            raise ValueError("--start must be <= --end")
        if hi > n_rows:
            raise ValueError(f"--end {hi} is past the worklist length {n_rows}")
        return [r for r in range(lo, hi + 1) if r not in completed]
    out: list[int] = []
    for r in range(1, n_rows + 1):
        if r in completed:
            continue
        out.append(r)
        if len(out) >= batch_size:
            break
    return out


def completed_from_progress(path: Path) -> set[int]:
    if not path.is_file():
        return set()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return set()
    rows = data.get("completed") or data.get("rows") or []
    return {int(x) for x in rows}


def write_progress(path: Path, completed: set[int], extra: Optional[dict] = None) -> None:
    payload = {
        "completed": sorted(int(x) for x in completed),
        "n_completed": len(completed),
        "updated_at_msk": msk_now_iso(),
    }
    if extra:
        payload.update(extra)
    atomic_write_json(path, payload)

class RobotsRules:
    """Minimal robots.txt checker for User-agent: *."""

    def __init__(self, text: str, user_agent: str = UA):
        self.raw = text or ""
        self.sitemaps: list[str] = []
        self.allows: list[str] = []
        self.disallows: list[str] = []
        self._parse(user_agent)

    def _parse(self, user_agent: str) -> None:
        ua_token = (user_agent or "*").split("/")[0].strip().lower()
        groups: list[tuple[list[str], list[tuple[str, str]]]] = []
        cur_ua: list[str] = []
        cur_rules: list[tuple[str, str]] = []

        def flush():
            nonlocal cur_ua, cur_rules
            if cur_ua:
                groups.append((cur_ua, cur_rules))
            cur_ua, cur_rules = [], []

        for raw in self.raw.splitlines():
            line = raw.split("#", 1)[0].strip()
            if not line or ":" not in line:
                continue
            key, val = line.split(":", 1)
            key, val = key.strip().lower(), val.strip()
            if key == "sitemap":
                if val:
                    self.sitemaps.append(val)
                continue
            if key == "user-agent":
                if cur_rules and cur_ua:
                    flush()
                    cur_ua = [val.lower()]
                elif cur_ua and not cur_rules:
                    cur_ua.append(val.lower())
                else:
                    flush()
                    cur_ua = [val.lower()]
                continue
            if key in {"allow", "disallow"}:
                if not cur_ua:
                    cur_ua = ["*"]
                cur_rules.append((key, val))
        flush()

        chosen: list[tuple[str, str]] = []
        star: list[tuple[str, str]] = []
        for uas, rules in groups:
            if any(u == "*" for u in uas):
                star = rules
            if any(ua_token == u or ua_token.startswith(u) for u in uas if u != "*"):
                chosen = rules
                break
        if not chosen:
            chosen = star
        for key, val in chosen:
            if key == "allow" and val:
                self.allows.append(val)
            elif key == "disallow":
                self.disallows.append(val)

    @staticmethod
    def _match(pattern: str, path: str) -> bool:
        if not pattern:
            return False
        escaped = ""
        i = 0
        while i < len(pattern):
            ch = pattern[i]
            if ch == "*":
                escaped += ".*"
            elif ch == "$" and i == len(pattern) - 1:
                escaped += "$"
            else:
                escaped += re.escape(ch)
            i += 1
        escaped = "^" + escaped
        try:
            return re.search(escaped, path) is not None
        except re.error:
            return path.startswith(pattern)

    def allowed(self, url: str) -> bool:
        p = urlparse(url)
        path = p.path or "/"
        if p.query:
            path = path + "?" + p.query
        longest_allow = -1
        longest_disallow = -1
        for rule in self.allows:
            if self._match(rule, path):
                longest_allow = max(longest_allow, len(rule))
        for rule in self.disallows:
            if self._match(rule, path):
                longest_disallow = max(longest_disallow, len(rule))
        if longest_disallow < 0:
            return True
        if longest_allow > longest_disallow:
            return True
        return False


@dataclass
class FetchResult:
    url: str
    status: Optional[int]
    body: str = ""
    cached: bool = False
    blocked: Optional[str] = None
    error: Optional[str] = None
    content_type: str = ""
    from_network: bool = False
    path: Optional[str] = None


class RateLimiter:
    def __init__(self, interval: float = DEFAULT_INTERVAL):
        self.interval = float(interval)
        self._last: dict[str, float] = {}
        self._lock = threading.Lock()

    def wait(self, site: str) -> None:
        with self._lock:
            last = self._last.get(site, 0.0)
            gap = self.interval + random.uniform(-INTERVAL_JITTER, INTERVAL_JITTER)
            gap = min(3.5, max(2.0, gap))
            sleep_for = gap - (time.time() - last)
            self._last[site] = time.time() + max(0.0, sleep_for)
        if sleep_for > 0:
            time.sleep(sleep_for)


class CachedFetcher:
    def __init__(
        self,
        cache_root: Path,
        log_path: Path,
        interval: float = DEFAULT_INTERVAL,
        offline: bool = False,
        user_agent: str = UA,
        robots: Optional[dict[str, RobotsRules]] = None,
        stats: Optional[dict] = None,
    ):
        self.cache_root = cache_root
        self.log_path = log_path
        self.limiter = RateLimiter(interval)
        self.offline = offline
        self.user_agent = user_agent
        self.robots = robots or {}
        self.stats = stats if stats is not None else defaultdict(int)
        self._stats_lock = threading.Lock()
        self._log_lock = threading.Lock()
        self.circuit_threshold = CIRCUIT_THRESHOLD
        self._circuit_fails: dict[str, int] = {}

    def cache_dir(self, site: str) -> Path:
        return self.cache_root / site

    def meta_path(self, site: str, url: str) -> Path:
        return self.cache_dir(site) / "meta" / f"{url_hash(url)}.json"

    def body_path(self, site: str, url: str, kind: str = "html") -> Path:
        ext = "xml" if kind == "xml" else "html"
        return self.cache_dir(site) / "html" / f"{url_hash(url)}.{ext}"

    def _bump(self, **keys: int) -> None:
        with self._stats_lock:
            for k, v in keys.items():
                self.stats[k] = int(self.stats.get(k, 0)) + v

    def load_cached(self, url: str) -> Optional[FetchResult]:
        site = site_of(url)
        if not site:
            return None
        meta_p = self.meta_path(site, url)
        if not meta_p.is_file():
            return None
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None
        status = meta.get("status")
        try:
            status_i = int(status) if status is not None else None
        except (TypeError, ValueError):
            status_i = None
        if status_i in {401, 402, 403}:
            try:
                meta_p.unlink()
            except OSError:
                pass
            return None
        body = ""
        body_p = meta.get("path")
        if body_p and Path(body_p).is_file():
            body = Path(body_p).read_text(encoding="utf-8", errors="replace")
        return FetchResult(
            url=meta.get("url") or canonical_url(url),
            status=meta.get("status"),
            body=body,
            cached=True,
            blocked=meta.get("blocked"),
            error=meta.get("error"),
            content_type=meta.get("content_type") or "",
            from_network=False,
            path=body_p,
        )

    def _store(self, site: str, result: FetchResult, kind: str = "html") -> FetchResult:
        try:
            status_i = int(result.status) if result.status is not None else None
        except (TypeError, ValueError):
            status_i = None
        if status_i in {401, 402, 403} and not result.blocked:
            return result
        if result.body and result.status in {200, 404} and not result.blocked:
            body_p = self.body_path(site, result.url, kind=kind)
            atomic_write_text(body_p, result.body)
            result.path = str(body_p)
        meta = {
            "url": result.url,
            "status": result.status,
            "blocked": result.blocked,
            "error": result.error,
            "content_type": result.content_type,
            "path": result.path,
            "bytes": len(result.body.encode("utf-8")) if result.body else 0,
            "fetched_at_msk": msk_now_iso(),
        }
        atomic_write_json(self.meta_path(site, result.url), meta)
        return result

    def _log(self, rec: dict) -> None:
        rec = dict(rec)
        rec["ts_msk"] = msk_now_iso()
        with self._log_lock:
            append_jsonl(self.log_path, rec)

    def get(self, url: str, force: bool = False, kind: str = "html") -> FetchResult:
        url = canonical_url(url)
        site = site_of(url)
        if not site:
            return FetchResult(url=url, status=None, error="unsupported_host", blocked="unsupported_host")
        if not force:
            cached = self.load_cached(url)
            if cached is not None:
                # A no-slash Seance permalink may be cached as 404 even though
                # the trailing-slash (and /articles/ redirect) works.
                if (
                    site == "seance"
                    and cached.status in {404, 410}
                    and not (urlparse(url).path or "").endswith("/")
                ):
                    retried = self.get(with_trailing_slash(url), force=False, kind=kind)
                    if retried.status == 200 and not retried.blocked:
                        return retried
                self._bump(**{f"cache_hit_{site}": 1})
                return cached
        if not url_allowed_by_policy(site, url):
            result = FetchResult(url=url, status=None, blocked="policy", error="site_policy_disallowed")
            self._bump(**{f"policy_block_{site}": 1})
            self._log({"url": url, "site": site, "status": None, "blocked": "policy", "cached": False})
            return result
        rules = self.robots.get(site)
        if rules is not None:
            advisory = "allow" if rules.allowed(url) else "disallow"
            self._log({"url": url, "site": site, "robots_advisory": advisory, "cached": False})
            if advisory == "disallow":
                self._bump(**{f"robots_advisory_disallow_{site}": 1})
        if self._circuit_fails.get(site, 0) >= self.circuit_threshold:
            raise CircuitOpen(
                f"site {site} circuit open after {self.circuit_threshold} consecutive 429/5xx"
            )
        if self.offline:
            return FetchResult(url=url, status=None, error="offline_uncached")

        last_err = None
        body = ""
        status = None
        ctype = ""
        for attempt in range(1, MAX_RETRIES + 1):
            self.limiter.wait(site)
            req = Request(
                url,
                headers={
                    "User-Agent": self.user_agent,
                    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                    "Accept-Language": "ru-RU,ru;q=0.9,en;q=0.8",
                },
            )
            try:
                with urlopen(req, timeout=TIMEOUT) as resp:
                    status = int(resp.status)
                    ctype = resp.headers.get("Content-Type") or ""
                    body = resp.read().decode("utf-8", errors="replace")
                    last_err = None
                    break
            except HTTPError as e:
                status = int(e.code)
                ctype = e.headers.get("Content-Type") if e.headers else ""
                try:
                    body = e.read().decode("utf-8", errors="replace")
                except Exception:
                    body = ""
                last_err = f"HTTPError: {status}"
                if status in {429} or status >= 500:
                    self._circuit_fails[site] = self._circuit_fails.get(site, 0) + 1
                    ra = parse_retry_after(e.headers.get("Retry-After") if e.headers else None)
                    if ra:
                        time.sleep(ra)
                    if self._circuit_fails[site] >= self.circuit_threshold:
                        raise CircuitOpen(
                            f"site {site} circuit open after {self.circuit_threshold} consecutive 429/5xx"
                        )
                if status in {404, 410, 400}:
                    break
                if status in {401, 402, 403}:
                    # Do not cache; surface and stop retrying this URL.
                    break
            except URLError as e:
                last_err = f"URLError: {e.reason}"
                status = None
            except Exception as e:
                last_err = f"{type(e).__name__}: {e}"
                status = None
            time.sleep(min(20, 2 ** attempt))

        self._bump(**{f"network_{site}": 1})
        if (
            site == "seance"
            and status in {404, 410}
            and not (urlparse(url).path or "").endswith("/")
        ):
            retried = self.get(with_trailing_slash(url), force=False, kind=kind)
            if retried.status == 200 and not retried.blocked:
                return retried
        if looks_like_login_wall(url, status, body, ctype):
            result = FetchResult(
                url=url,
                status=status,
                body=body[:2000],
                blocked="login_wall",
                error="login_or_sber_id_wall",
                content_type=ctype,
                from_network=True,
            )
            self._store(site, result, kind=kind)
            self._log({"url": url, "site": site, "status": status, "blocked": "login_wall", "cached": False})
            return result

        result = FetchResult(
            url=url,
            status=status,
            body=body,
            error=None if status in {200} else (last_err or ("404" if status == 404 else last_err)),
            content_type=ctype,
            from_network=True,
        )
        if status == 200 or (status is not None and 200 <= int(status) < 300):
            self._circuit_fails[site] = 0
        # Persist only durable outcomes so a timeout is retried on the next run.
        # Never cache 401/402/403 (or 429/5xx).
        durable = status in {200, 404, 410, 400} or bool(result.blocked)
        if status in {401, 402, 403}:
            durable = False
        if durable:
            self._store(site, result, kind=kind)
        self._log(
            {
                "url": url,
                "site": site,
                "status": status,
                "blocked": None,
                "error": result.error,
                "cached": False,
                "bytes": len(body.encode("utf-8")) if body else 0,
                "stored": bool(durable),
            }
        )
        return result


def with_trailing_slash(url: str) -> str:
    """WordPress article permalinks on seance.ru 404 without a trailing slash
    and then redirect /blog/reviews/{slug}/ to /articles/{slug}/."""
    url = (url or "").strip()
    if not url:
        return url
    p = urlparse(url)
    path = p.path or "/"
    if path != "/" and not path.endswith("/") and not re.search(r"\.[a-zA-Z0-9]{2,4}$", path):
        path = path + "/"
    return urlunparse((p.scheme, p.netloc, path, p.params, p.query, p.fragment))


def seance_article_url(url: str) -> str:
    url = canonical_url(url)
    path = urlparse(url).path or ""
    if path.startswith("/films/"):
        return url
    return with_trailing_slash(url)


def titles_compatible(a: str, b: str) -> bool:
    """True only if the two titles name the same work.

    A short title is not compatible with a longer quoted title that has
    leftover words (sequel numbers, «королевы», episode markers). This
    stops «Правосудие» matching «Правосудие королевы».
    """
    na = normalize_title(strip_kion_suffix(a))
    nb = normalize_title(strip_kion_suffix(b))
    if not na or not nb:
        return False
    if na == nb:
        return True
    short, long = (na, nb) if len(na) <= len(nb) else (nb, na)
    st, lt = short.split(), long.split()
    if not st or len(lt) < len(st):
        return False
    sequel_extra = {"часть", "сезон", "серия", "эпизод", "part", "episode", "season"}
    for i in range(len(lt) - len(st) + 1):
        if lt[i : i + len(st)] == st:
            extra = lt[:i] + lt[i + len(st) :]
            if any(re.fullmatch(r"\d+", tok) or tok in sequel_extra for tok in extra):
                return False
            if extra:
                return False
            return True
    return False


def quoted_titles(text: str) -> list[str]:
    text = unescape(text or "")
    found = re.findall(r"«([^»]{2,80})»", text)
    found += re.findall(r'"([^"]{2,80})"', text)
    return [x.strip() for x in found if x.strip()]


def article_about_film(
    film_title: str,
    original: str,
    article_title: str,
    url: str,
    text: str = "",
) -> bool:
    """True if the article is about this Kion title, not a related/sequel film."""
    names = [
        t
        for t in (strip_kion_suffix(film_title or ""), strip_kion_suffix(original or ""))
        if t and len(normalize_title(t)) >= 4
    ]
    if not names:
        return False
    quotes = quoted_titles(article_title or "")
    if quotes:
        return any(titles_compatible(q, n) for q in quotes for n in names)
    hay = normalize_title(" ".join(x for x in (article_title, (text or "")[:2500]) if x))
    path_n = slug_norm(urlparse(url or "").path)
    for n in names:
        nn = normalize_title(n)
        if len(nn) >= 10 and nn in hay:
            return True
        # prefer a distinctive multi-word / long slug in the URL or title
        for sl in title_slugs(n):
            if ("-" in sl or len(sl) >= 10) and (sl in path_n or sl in slug_norm(article_title or "")):
                return True
        # last resort: the full normalized title appears in the body
        if len(nn) >= 6 and nn in hay:
            return True
    return False


def classify_seance_article(url: str, title: str) -> str:

    path = urlparse(url).path or ""
    title_n = unescape(title or "")
    if SEANCE_EXCLUDE_PATH.search(path) or SEANCE_EXCLUDE_TITLE.search(title_n):
        return "exclude"
    if SEANCE_INCLUDE_PATH.search(path) or re.search(r"реценз", title_n, re.I):
        return "review"
    if "«" in title_n or "»" in title_n:
        return "review"
    if path.startswith("/blog/"):
        return "candidate"
    return "candidate"


def classify_daily_article(url: str, title: str) -> str:
    blob = f"{url} {unescape(title or '')}"
    if DAILY_EXCLUDE.search(blob):
        return "exclude"
    if DAILY_INCLUDE.search(blob) or re.search(r"реценз", blob, re.I):
        return "review"
    return "candidate"


def parse_seance_film_page(url: str, html: str) -> dict:
    soup = BeautifulSoup(html, "lxml")
    title_el = soup.find("title")
    page_title = unescape(title_el.get_text(" ", strip=True) if title_el else "")
    page_title = re.sub(r"\s*[–—-]\s*Журнал «Сеанс»\s*$", "", page_title).strip()
    articles = []
    seen = set()
    for fig in soup.select("figure.film_item, li.wide_two_column_item"):
        a = fig.find("a", href=True)
        if not a:
            continue
        href = seance_article_url(urljoin(SEANCE_BASE, a["href"]))
        if href in seen:
            continue
        title_p = fig.select_one("p.title, .title, .info .title, h2, h3")
        atitle = unescape(title_p.get_text(" ", strip=True) if title_p else a.get_text(" ", strip=True))
        author_el = fig.select_one(".films_producer, .author, address.author")
        author = unescape(author_el.get_text(" ", strip=True) if author_el else "")
        time_el = fig.find("time")
        dt = None
        if time_el is not None:
            dt = parse_iso_date(time_el.get("datetime") or time_el.get_text(" ", strip=True))
        if site_of(href) != "seance":
            continue
        seen.add(href)
        articles.append(
            {
                "url": href,
                "title": atitle,
                "author": author or None,
                "date": dt,
                "class": classify_seance_article(href, atitle),
            }
        )
    if not articles:
        for a in soup.find_all("a", href=True):
            href = seance_article_url(urljoin(SEANCE_BASE, a["href"]))
            path = urlparse(href).path or ""
            if not (path.startswith("/blog/") or path.startswith("/n/")):
                continue
            if href in seen or href.rstrip("/") == canonical_url(url):
                continue
            atitle = unescape(a.get_text(" ", strip=True))
            if not atitle or len(atitle) < 4:
                continue
            seen.add(href)
            articles.append(
                {
                    "url": href,
                    "title": atitle,
                    "author": None,
                    "date": None,
                    "class": classify_seance_article(href, atitle),
                }
            )
    return {"film_title": page_title, "articles": articles}


def parse_seance_review(url: str, html: str) -> dict:
    soup = BeautifulSoup(html, "lxml")
    h1 = soup.select_one("h1, h1.with_highlighter")
    title = unescape(h1.get_text(" ", strip=True) if h1 else "")
    if not title:
        t = soup.find("title")
        title = unescape(t.get_text(" ", strip=True) if t else "")
        title = re.sub(r"\s*[–—-]\s*Журнал «Сеанс»\s*$", "", title).strip()
    author = None
    addr = soup.select_one("div.author_names address.author, address.author")
    if addr:
        author = unescape(addr.get_text(" ", strip=True)) or None
    time_el = soup.select_one("div.dates time, header time, time[datetime]")
    published = None
    if time_el is not None:
        published = parse_iso_date(time_el.get("datetime") or time_el.get_text(" ", strip=True))
    paragraphs = []
    main = soup.select_one("div.content")
    if main:
        intro = main.select_one("p.material_introduction")
        if intro:
            paragraphs.append(intro)
        for p in main.find_all("p"):
            if p.get("class") and "material_introduction" in p.get("class"):
                continue
            if p.find_parent(class_=re.compile(r"also_read|navigation|footer|subscribe")):
                continue
            paragraphs.append(p)
    chunks = []
    for p in paragraphs:
        t = unescape(p.get_text(" ", strip=True))
        if len(t) >= 40:
            chunks.append(t)
    text = SPACE_RE.sub(" ", " ".join(chunks)).strip()
    return {"title": title, "author": author, "date": published, "text": text, "word_count": word_count(text)}


def parse_daily_review(url: str, html: str) -> dict:
    soup = BeautifulSoup(html, "lxml")
    title = ""
    og = soup.find("meta", attrs={"property": "og:title"})
    if og and og.get("content"):
        title = unescape(og["content"])
    if not title:
        el = soup.select_one("h1, [class*='MaterialTitle'], title")
        title = unescape(el.get_text(" ", strip=True) if el else "")
        title = re.sub(r"\s*[–—-]\s*Афиша Daily\s*$", "", title).strip()
    author = None
    for el in soup.select("[class*='CreatedWhenAndBy_Author']"):
        name = unescape(el.get_text(" ", strip=True))
        if not name:
            continue
        if name.lower() in {"афиша", "daily", "афиша daily"}:
            continue
        name = re.sub(r"^\s*Афиша\s*Daily\s*", "", name).strip()
        name = re.sub(r"\s+\d{1,2}\s+\w+\s+\d{4}\s*$", "", name).strip()
        if name:
            author = name
            break
    if not author:
        m = re.search(
            r"рецензия на фильм .+ от ([А-ЯЁ][а-яёА-ЯЁ\-]+(?:\s+[А-ЯЁ][а-яёА-ЯЁ\-]+)+)",
            title,
            flags=re.I,
        )
        if m:
            author = m.group(1).strip()
    published = None
    time_el = soup.find("time")
    if time_el is not None:
        published = parse_iso_date(
            time_el.get("datetime") or time_el.get("dateTime") or time_el.get_text(" ", strip=True)
        )
    chunks = []
    lead = soup.select_one("[class*='MaterialLead']")
    if lead:
        t = unescape(lead.get_text(" ", strip=True))
        if len(t) >= 40:
            chunks.append(t)
    for el in soup.select("[class*='Text_Text'], [class*='Details_Text']"):
        t = unescape(el.get_text(" ", strip=True))
        if len(t) >= 40:
            chunks.append(t)
    if not chunks:
        for p in soup.find_all("p"):
            t = unescape(p.get_text(" ", strip=True))
            if len(t) >= 80:
                chunks.append(t)
    deduped = []
    for c in chunks:
        if not deduped or c != deduped[-1]:
            deduped.append(c)
    text = SPACE_RE.sub(" ", " ".join(deduped)).strip()
    return {"title": title, "author": author, "date": published, "text": text, "word_count": word_count(text)}


def parse_sitemap_locs(xml_text: str) -> list[str]:
    return [unescape(u.strip()) for u in re.findall(r"<loc>\s*(.*?)\s*</loc>", xml_text or "", flags=re.I)]

@dataclass
class CollectConfig:
    out: Path = DEFAULT_OUT
    cache: Path = DEFAULT_CACHE
    worklist: Path = DEFAULT_WORKLIST
    brfrd: Path = DEFAULT_BRFRD
    batch_size: int = DEFAULT_BATCH
    start: Optional[int] = None
    end: Optional[int] = None
    interval: float = DEFAULT_INTERVAL
    year_tol: int = YEAR_TOL
    offline: bool = False
    user_agent: str = UA


class Paths:
    def __init__(self, out: Path, cache: Path):
        self.out = out
        self.cache = cache

    def ensure(self) -> None:
        for p in (
            self.out,
            self.out / "index",
            self.out / "match",
            self.out / "fetch",
            self.cache / "seance" / "html",
            self.cache / "seance" / "meta",
            self.cache / "afisha_daily" / "html",
            self.cache / "afisha_daily" / "meta",
        ):
            p.mkdir(parents=True, exist_ok=True)

    @property
    def fetch_log(self) -> Path:
        return self.out / "fetch_log.jsonl"

    @property
    def index_summary(self) -> Path:
        return self.out / "index" / "summary.json"

    @property
    def seance_films(self) -> Path:
        return self.out / "index" / "seance_films.parquet"

    @property
    def daily_cinema(self) -> Path:
        return self.out / "index" / "daily_cinema.parquet"

    @property
    def match_progress(self) -> Path:
        return self.out / "match" / "progress.json"

    @property
    def fetch_progress(self) -> Path:
        return self.out / "fetch" / "progress.json"

    def match_row(self, row_no: int) -> Path:
        return self.out / "match" / f"{int(row_no):05d}.json"

    def fetch_row(self, row_no: int) -> Path:
        return self.out / "fetch" / f"{int(row_no):05d}.json"

    @property
    def reviews_parquet(self) -> Path:
        return self.out / "critic_reviews.parquet"

    @property
    def reviews_csv(self) -> Path:
        return self.out / "critic_reviews.csv"

    @property
    def candidates(self) -> Path:
        return self.out / "candidates.parquet"

    @property
    def build_summary(self) -> Path:
        return self.out / "build_summary.json"

    @property
    def readme(self) -> Path:
        return self.out / "README.md"

    @property
    def review_queue(self) -> Path:
        return self.out / "review_queue.csv"

    @property
    def manual_decisions(self) -> Path:
        return self.out / "manual_decisions.csv"


def load_brfrd(path: Path) -> pd.DataFrame:
    parts = []
    for name in ("train.parquet", "validation.parquet"):
        p = path / name
        if p.is_file():
            parts.append(pd.read_parquet(p))
    if not parts:
        raise FileNotFoundError(f"BRFRD parquet not found in {path}")
    df = pd.concat(parts, ignore_index=True)
    if "full review url" in df.columns:
        df = df.drop_duplicates(subset=["review", "full review url"], keep="first")
    return df


def build_kion_title_index(work: pd.DataFrame) -> dict[str, list[dict]]:
    idx: dict[str, list[dict]] = defaultdict(list)
    for row in work.to_dict(orient="records"):
        rec = {
            "row_no": int(row["row_no"]),
            "item_id": int(row["item_id"]),
            "year": year_to_int(row.get("year")),
            "title": row.get("title") or "",
            "original_title": row.get("original_title") or "",
        }
        for raw in (rec["title"], rec["original_title"]):
            n = normalize_title(strip_kion_suffix(raw))
            if len(n) >= 3 and rec not in idx[n]:
                idx[n].append(rec)
    return idx


def match_brfrd_for_batch(
    br: pd.DataFrame,
    full_index: dict[str, list[dict]],
    batch_row_nos: set[int],
    year_tol: int = YEAR_TOL,
) -> tuple[list[dict], list[dict]]:
    strict: list[dict] = []
    soft: list[dict] = []
    for rec in br.to_dict(orient="records"):
        text = str(rec.get("review") or "")
        url = str(rec.get("full review url") or "")
        quotes = extract_quoted(text)
        if not quotes:
            continue
        items: dict[int, dict] = {}
        for q in quotes:
            for hit in full_index.get(q, []):
                items[hit["item_id"]] = hit
        if not items:
            continue
        url_year = unique_film_year_in_url(url)
        published = parse_iso_date(str(rec.get("published") or ""))
        if published is None:
            pub = str(rec.get("published") or "")
            m = re.match(r"(\d{4})-(\d{1,2})-(\d{1,2})$", pub)
            if m:
                try:
                    published = date(int(m.group(1)), int(m.group(2)), int(m.group(3))).isoformat()
                except ValueError:
                    published = None
        base = {
            "source": "brfrd",
            "url": url,
            "text": text,
            "word_count": word_count(text),
            "is_fragment": True,
            "date": published,
            "critic_author": None,
            "quotes": quotes,
            "url_year": url_year,
            "rating": rec.get("rating"),
        }

        def attach(hit: dict, match_type: str, kind: str) -> dict:
            row = dict(base)
            row.update(
                {
                    "kion_item_id": hit["item_id"],
                    "row_no": hit["row_no"],
                    "film_title": strip_kion_suffix(hit["title"]),
                    "original_title": strip_kion_suffix(hit["original_title"]),
                    "year": hit["year"],
                    "match_type": match_type,
                    "kind": kind,
                }
            )
            return row

        if url_year is not None:
            kept = [
                h
                for h in items.values()
                if h["year"] is not None and year_compatible(h["year"], url_year, year_tol)
            ]
            distinctive = any(is_distinctive_quote(q) for q in quotes if q in full_index)
            if len(kept) == 1 and distinctive:
                hit = kept[0]
                if hit["row_no"] in batch_row_nos:
                    strict.append(attach(hit, "brfrd_quote+year", "strict"))
                continue
            touched = [h for h in kept if h["row_no"] in batch_row_nos]
            if not touched:
                touched = [h for h in items.values() if h["row_no"] in batch_row_nos]
                reason = "brfrd_year_mismatch" if touched else None
            else:
                reason = "brfrd_quote+year_soft"
            if touched and reason:
                for hit in touched:
                    soft.append(attach(hit, reason, "soft"))
        else:
            if len(items) == 1:
                hit = next(iter(items.values()))
                if hit["row_no"] in batch_row_nos:
                    soft.append(attach(hit, "brfrd_quote", "soft"))
            else:
                for hit in items.values():
                    if hit["row_no"] in batch_row_nos:
                        soft.append(attach(hit, "brfrd_quote_ambiguous", "soft"))
    return strict, soft


def match_seance_row(row: dict, slug_index: dict[str, list[str]]) -> dict:
    slugs = all_title_slugs(row.get("title") or "", row.get("original_title") or "")
    urls: list[str] = []
    for sl in slugs:
        urls.extend(slug_index.get(sl, []))
    urls = list(dict.fromkeys(urls))
    if len(urls) == 1:
        status, mtype = "unique", "seance_slug"
    elif len(urls) > 1:
        status, mtype = "ambiguous", "seance_slug_ambiguous"
    else:
        status, mtype = "none", None
    return {
        "row_no": int(row["row_no"]),
        "item_id": int(row["item_id"]),
        "status": status,
        "match_type": mtype,
        "film_urls": urls,
        "title": display_title(row),
        "original_title": display_original(row),
        "year": year_to_int(row.get("year")),
    }


def match_daily_row(row: dict, cinema_index: list[dict]) -> dict:
    slugs = sorted(
        {s for s in all_title_slugs(row.get("title") or "", row.get("original_title") or "") if s},
        key=len,
        reverse=True,
    )
    hits: list[str] = []
    used = set()
    year = year_to_int(row.get("year"))
    for sl in slugs:
        distinctive = "-" in sl or len(sl) >= 10
        for rec in cinema_index:
            url = rec["url"]
            compact = rec["slug"]
            wrapped = f"-{compact}-"
            if not (f"-{sl}-" in wrapped or compact == sl or compact.endswith("-" + sl) or compact.startswith(sl + "-")):
                continue
            if not distinctive:
                tokens = compact.split("-")
                named = tokens[1:] if tokens and tokens[0].isdigit() else tokens
                if sl not in named[:6] and str(year or "") not in compact:
                    continue
            if url not in used:
                used.add(url)
                hits.append(url)
    hits = list(dict.fromkeys(hits))
    if len(hits) == 1:
        status, mtype = "unique", "daily_slug"
    elif len(hits) > 1:
        status, mtype = "ambiguous", "daily_slug_ambiguous"
    else:
        status, mtype = "none", None
    return {
        "row_no": int(row["row_no"]),
        "item_id": int(row["item_id"]),
        "status": status,
        "match_type": mtype,
        "article_urls": hits[:20],
        "title": display_title(row),
        "original_title": display_original(row),
        "year": year,
    }


def make_case_id(source, url, kion_item_id) -> str:
    """Stable id: sha1(source|canonical_url|kion_item_id)."""
    raw = f"{source}|{canonical_url(url or '')}|{int(kion_item_id)}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def content_hash(text: str) -> str:
    norm = unicodedata.normalize("NFC", (text or "").strip())
    norm = re.sub(r"\s+", " ", norm)
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def text_snippet(text: str, n: int = 300) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())[:n]


def auto_flags_for(rec: dict) -> list[str]:
    """Heuristic flags for the reviewer. They never auto-accept a text."""
    flags: list[str] = []
    title = unescape(str(rec.get("page_title") or ""))
    url = str(rec.get("url") or "")
    path = urlparse(url).path.lower()
    text = str(rec.get("text") or "")
    film = str(rec.get("film_title") or "")
    original = str(rec.get("original_title") or "")
    match_type = str(rec.get("match_type") or "")
    klass = str(rec.get("class") or "")
    hay = f"{title} {url} {text[:2500]}"

    if rec.get("cache_status") == "missing" or not text.strip():
        flags.append("missing_text")
    if "/esse/" in path or re.search(r"\bэссе\b", title + " " + path, re.I):
        flags.append("essay")
    if re.search(r"интервью|[-_/]intervyu(?:/|$)|[-_/]interview(?:/|$)|/portrait/|/portret", path + " " + title, re.I):
        flags.append("interview")
    if re.search(r"что смотреть|подборка|кинорасписание|новинки на", title, re.I):
        flags.append("listicle")
    if "/festivali/" in path or re.search(r"канн-|канны-|итоги фестив", title, re.I):
        flags.append("festival_recap")
    if "/xronika/" in path or re.search(r"^хроника", title, re.I):
        flags.append("chronicle")
    if re.search(r"сезон\s*\d|серия\s*\d|эпизод\s*\d|s\d+e\d+", title + " " + url, re.I):
        flags.append("episode")
    if match_type in {"seance_other_film", "daily_other_film", "seance_excluded", "daily_excluded"} or rec.get("about_film") is False:
        flags.append("other_film")
    if "year_mismatch" in match_type:
        flags.append("year_mismatch")
    if "ambiguous" in match_type:
        flags.append("ambiguous")
    if re.search(r"\bновост", title, re.I):
        flags.append("news")

    # sequel / remake number in the page title that the Kion title lacks
    fn = normalize_title(strip_kion_suffix(film))
    pn = normalize_title(title)
    if fn and pn:
        st, lt = fn.split(), pn.split()
        if st:
            for i in range(0, max(0, len(lt) - len(st) + 1)):
                if lt[i : i + len(st)] == st:
                    rest = lt[i + len(st) : i + len(st) + 2]
                    if rest and (re.fullmatch(r"\d+", rest[0]) or rest[0] in {"часть", "part"}):
                        if not any(re.fullmatch(r"\d+", tok) for tok in st):
                            flags.append("sequel")
                    break
    # quoted titles in the page that are not compatible with the Kion film
    quotes = quoted_titles(title) + quoted_titles(text[:1500])
    names = [x for x in (film, original) if x]
    if quotes and names:
        if not any(titles_compatible(q, n) for q in quotes for n in names):
            if "other_film" not in flags and rec.get("about_film") is not True:
                flags.append("other_title_mention")
        else:
            # e.g. «Супер Майк-3» vs «Супер Майк»
            for q in quotes:
                for n in names:
                    qn, nn = normalize_title(q), normalize_title(strip_kion_suffix(n))
                    if nn and qn.startswith(nn) and re.search(r"\d+", qn[len(nn) :]):
                        if "sequel" not in flags:
                            flags.append("sequel")
    # unique flags, stable order
    seen = []
    for f in flags:
        if f not in seen:
            seen.append(f)
    return seen


def enrich_queue_record(rec: dict) -> dict:
    out = dict(rec)
    source = out.get("source") or ""
    url = out.get("url") or ""
    kid = int(out.get("kion_item_id") or 0)
    out["case_id"] = make_case_id(source, url, kid)
    out["content_hash"] = content_hash(out.get("text") or "")
    out["snippet"] = text_snippet(out.get("text") or "", 300)
    out["auto_flags"] = "|".join(auto_flags_for(out))
    out.setdefault("would_auto_accept", False)
    out.setdefault("cache_status", "ok" if (out.get("text") or "").strip() else "missing")
    return out


def load_manual_decisions(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    frame = pd.read_csv(path, dtype=str).fillna("")
    out: dict[str, dict] = {}
    for rec in frame.to_dict(orient="records"):
        cid = str(rec.get("case_id") or "").strip()
        if cid:
            out[cid] = rec
    return out


DECISION_COLUMNS = [
    "case_id",
    "decision",
    "reason",
    "reviewed_at_msk",
    "content_hash",
    "source",
    "url",
    "kion_item_id",
    "row_no",
    "film_title",
]


def append_local_decisions(queue: list[dict], decisions: dict[str, dict], path: Path) -> int:
    """Write accept/reject for cases the judge must not see. Existing decisions stay."""
    new_rows: list[dict] = []
    now = msk_now_iso()
    for rec in queue:
        cid = str(rec.get("case_id") or "").strip()
        if not cid or cid in decisions:
            continue
        disposition = queue_disposition(rec)
        if disposition not in {ACCEPT, REJECT}:
            continue
        row = {
            "case_id": cid,
            "decision": disposition,
            "reason": local_reason(rec, disposition),
            "reviewed_at_msk": now,
            "content_hash": rec.get("content_hash") or "",
            "source": rec.get("source") or "",
            "url": rec.get("url") or "",
            "kion_item_id": rec.get("kion_item_id") or "",
            "row_no": rec.get("row_no") or "",
            "film_title": rec.get("film_title") or "",
        }
        decisions[cid] = row
        new_rows.append(row)
    if not new_rows:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    fresh = not path.is_file() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=DECISION_COLUMNS, lineterminator="\n", extrasaction="ignore")
        if fresh:
            writer.writeheader()
        writer.writerows(new_rows)
    return len(new_rows)


def apply_manual_gate(queue: list[dict], decisions: dict[str, dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """Split queue into accepted / rejected / pending. Never auto-accepts."""
    accepted: list[dict] = []
    rejected: list[dict] = []
    pending: list[dict] = []
    for rec in queue:
        cid = rec["case_id"]
        dec = decisions.get(cid)
        missing = rec.get("cache_status") == "missing" or not (rec.get("text") or "").strip()
        # A named reject closes a card even when the page has no text.
        # An accept of empty text stays pending: there is nothing to publish.
        if dec and str(dec.get("decision") or "").strip().lower() == "reject":
            stored_hash = str(dec.get("content_hash") or "").strip()
            if stored_hash and stored_hash != rec["content_hash"]:
                rec = dict(rec)
                rec["gate_status"] = "pending"
                rec["gate_reason"] = "content_hash_changed"
                pending.append(rec)
                continue
            rec = dict(rec)
            rec["gate_reason"] = str(dec.get("reason") or "")
            rec["reviewed_at_msk"] = str(dec.get("reviewed_at_msk") or "")
            rec["gate_status"] = "rejected"
            rejected.append(rec)
            continue
        if missing:
            rec = dict(rec)
            rec["gate_status"] = "pending"
            rec["gate_reason"] = "missing_text_or_cache"
            pending.append(rec)
            continue
        if not dec:
            rec = dict(rec)
            rec["gate_status"] = "pending"
            rec["gate_reason"] = "no_decision"
            pending.append(rec)
            continue
        decision = str(dec.get("decision") or "").strip().lower()
        stored_hash = str(dec.get("content_hash") or "").strip()
        if stored_hash and stored_hash != rec["content_hash"]:
            rec = dict(rec)
            rec["gate_status"] = "pending"
            rec["gate_reason"] = "content_hash_changed"
            pending.append(rec)
            continue
        rec = dict(rec)
        rec["gate_reason"] = str(dec.get("reason") or "")
        rec["reviewed_at_msk"] = str(dec.get("reviewed_at_msk") or "")
        if decision == "accept":
            rec["gate_status"] = "accepted"
            accepted.append(rec)
        elif decision == "reject":
            rec["gate_status"] = "rejected"
            rejected.append(rec)
        else:
            rec["gate_status"] = "pending"
            rec["gate_reason"] = rec["gate_reason"] or f"unknown_decision:{decision}"
            pending.append(rec)
    return accepted, rejected, pending


class CriticCollector:
    def __init__(self, cfg: CollectConfig, fetcher: Optional[CachedFetcher] = None):
        self.cfg = cfg
        self.paths = Paths(cfg.out, cfg.cache)
        self.paths.ensure()
        self.stop_flag = {"stop": False, "signum": None}
        self.robots: dict[str, RobotsRules] = {}
        self.stats: dict = defaultdict(int)
        self.fetcher = fetcher or CachedFetcher(
            cache_root=cfg.cache,
            log_path=self.paths.fetch_log,
            interval=cfg.interval,
            offline=cfg.offline,
            user_agent=cfg.user_agent,
            robots=self.robots,
            stats=self.stats,
        )
        self._seance_slug_index: Optional[dict[str, list[str]]] = None
        self._daily_cinema: Optional[list[dict]] = None

    def _robots_cache_is_fresh(self, url: str) -> bool:
        site = site_of(url)
        if not site:
            return False
        meta_p = self.fetcher.meta_path(site, url)
        if not meta_p.is_file():
            return False
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return False
        ts = meta.get("fetched_at_msk") or meta.get("fetched_at")
        if not ts:
            return False
        try:
            fetched = datetime.fromisoformat(str(ts))
        except ValueError:
            return False
        if fetched.tzinfo is None:
            fetched = fetched.replace(tzinfo=MSK)
        return (msk_now() - fetched) <= ROBOTS_TTL

    def _load_robots_from_cache_or_none(self, site: str, url: str) -> Optional[RobotsRules]:
        cached = self.fetcher.load_cached(url)
        if cached and cached.status == 200 and cached.body and self._robots_cache_is_fresh(url):
            rules = RobotsRules(cached.body, self.cfg.user_agent)
            self.robots[site] = rules
            self.fetcher.robots = self.robots
            return rules
        return None

    def _fetch_robots(self, site: str, url: str) -> RobotsRules:
        existing = self._load_robots_from_cache_or_none(site, url)
        if existing:
            return existing
        res = self.fetcher.get(url, kind="html")
        text = res.body if res.status == 200 else ""
        rules = RobotsRules(text, self.cfg.user_agent)
        self.robots[site] = rules
        self.fetcher.robots = self.robots
        return rules

    def run_index(self) -> dict:
        t0 = time.time()
        seance_robots = self._fetch_robots("seance", f"{SEANCE_BASE}/robots.txt")
        daily_robots = self._fetch_robots("afisha_daily", f"{DAILY_BASE}/robots.txt")

        seance_index = self.fetcher.get(f"{SEANCE_BASE}/sitemap.xml", kind="xml")
        daily_index = self.fetcher.get(f"{DAILY_BASE}/sitemap.xml", kind="xml")

        seance_film_urls: list[str] = []
        seance_tax = None
        if seance_index.status == 200:
            for loc in parse_sitemap_locs(seance_index.body):
                if "sitemap-tax-film.xml" in loc:
                    seance_tax = loc
                    break
        if seance_tax:
            tax = self.fetcher.get(canonical_url(seance_tax), kind="xml")
            if tax.status == 200:
                seance_film_urls = [
                    canonical_url(u) for u in parse_sitemap_locs(tax.body) if "/films/" in u
                ]

        daily_cinema_urls: list[str] = []
        if daily_index.status == 200:
            cinema_smap = None
            for loc in parse_sitemap_locs(daily_index.body):
                if "sitemap-rubric-cinema.xml" in loc:
                    cinema_smap = loc
                    break
            if cinema_smap:
                allowed = daily_robots.allowed(cinema_smap)
                print(
                    f"robots.txt advisory for daily cinema sitemap: "
                    f"{'allow' if allowed else 'disallow'} (not used as a gate)",
                    flush=True,
                )
                cin = self.fetcher.get(canonical_url(cinema_smap), kind="xml")
                if cin.status == 200:
                    daily_cinema_urls = [
                        canonical_url(u) for u in parse_sitemap_locs(cin.body) if "/cinema/" in u
                    ]

        seance_rows = []
        for u in seance_film_urls:
            path = urlparse(u).path or ""
            m = re.search(r"/films/([^/]+)/?$", path)
            slug = m.group(1) if m else ""
            seance_rows.append({"url": u, "slug": slug, "slug_norm": slug_norm(slug)})
        seance_df = pd.DataFrame(seance_rows) if seance_rows else pd.DataFrame(columns=["url", "slug", "slug_norm"])
        atomic_write_dataframe(self.paths.seance_films, seance_df)

        daily_rows = []
        for u in daily_cinema_urls:
            path = urlparse(u).path or ""
            rest = path.strip("/").split("/", 1)[-1] if path.strip("/") else ""
            daily_rows.append({"url": u, "path": path, "slug": rest})
        daily_df = pd.DataFrame(daily_rows) if daily_rows else pd.DataFrame(columns=["url", "path", "slug"])
        atomic_write_dataframe(self.paths.daily_cinema, daily_df)

        summary = {
            "stage": "index",
            "seance_film_pages": int(len(seance_df)),
            "daily_cinema_urls": int(len(daily_df)),
            "seance_robots_sitemaps": seance_robots.sitemaps,
            "daily_robots_sitemaps": daily_robots.sitemaps,
            "network": {k: int(v) for k, v in self.stats.items() if str(k).startswith("network_")},
            "cache_hits": {k: int(v) for k, v in self.stats.items() if str(k).startswith("cache_hit_")},
            "elapsed_s": round(time.time() - t0, 2),
            "updated_at_msk": msk_now_iso(),
        }
        atomic_write_json(self.paths.index_summary, summary)
        print(
            f"index done: seance films={len(seance_df)} daily cinema={len(daily_df)} "
            f"network={summary['network']} elapsed={summary['elapsed_s']}s",
            flush=True,
        )
        return summary

    def seance_slug_index(self) -> dict[str, list[str]]:
        if self._seance_slug_index is None:
            if not self.paths.seance_films.is_file():
                raise FileNotFoundError("run the 'index' subcommand first (seance films sitemap)")
            df = pd.read_parquet(self.paths.seance_films)
            idx: dict[str, list[str]] = defaultdict(list)
            for rec in df.to_dict(orient="records"):
                idx[slug_norm(rec["slug"])].append(rec["url"])
                idx[slug_norm(rec.get("slug_norm") or rec["slug"])].append(rec["url"])
            self._seance_slug_index = {k: list(dict.fromkeys(v)) for k, v in idx.items()}
        return self._seance_slug_index

    def daily_cinema_index(self) -> list[dict]:
        if self._daily_cinema is None:
            if not self.paths.daily_cinema.is_file():
                raise FileNotFoundError("run the 'index' subcommand first (daily cinema sitemap)")
            self._daily_cinema = pd.read_parquet(self.paths.daily_cinema).to_dict(orient="records")
        return self._daily_cinema

    def load_rows(self) -> pd.DataFrame:
        return load_worklist(self.cfg.worklist)

    def _scan_completed(self, folder: Path, progress: Path) -> set[int]:
        done = completed_from_progress(progress)
        for p in folder.glob("*.json"):
            if p.name == "progress.json":
                continue
            try:
                done.add(int(p.stem))
            except ValueError:
                continue
        return done

    def run_match(self) -> dict:
        work = self.load_rows()
        completed = self._scan_completed(self.paths.out / "match", self.paths.match_progress)
        batch = select_batch(len(work), completed, self.cfg.batch_size, self.cfg.start, self.cfg.end)
        print(f"match batch: {len(batch)} rows (completed already {len(completed)})", flush=True)
        if not batch:
            summary = {
                "stage": "match",
                "rows_this_run": 0,
                "rows_completed_total": len(completed),
                "unique_seance": 0,
                "unique_daily": 0,
                "brfrd_strict_this_batch": 0,
                "stopped_early": False,
                "updated_at_msk": msk_now_iso(),
            }
            print(
                f"match done: rows=0 seance_unique=0 daily_unique=0 brfrd_strict=0 "
                f"(all requested rows already cached)",
                flush=True,
            )
            return summary
        slug_idx = self.seance_slug_index()
        daily_idx = self.daily_cinema_index()
        full_index = build_kion_title_index(work)
        br = load_brfrd(self.cfg.brfrd)
        br_strict, br_soft = match_brfrd_for_batch(br, full_index, set(batch), self.cfg.year_tol)
        br_by_row: dict[int, list[dict]] = defaultdict(list)
        for rec in br_strict + br_soft:
            br_by_row[int(rec["row_no"])].append(rec)

        n_unique_seance = n_unique_daily = n_strict_brfrd = 0
        rows_done = 0
        for row_no in batch:
            if self.stop_flag["stop"]:
                break
            row = work[work["row_no"] == row_no].iloc[0].to_dict()
            seance = match_seance_row(row, slug_idx)
            daily = match_daily_row(row, daily_idx)
            brs = br_by_row.get(row_no, [])
            doc = {
                "row_no": row_no,
                "item_id": int(row["item_id"]),
                "title": display_title(row),
                "original_title": display_original(row),
                "year": year_to_int(row.get("year")),
                "type": row.get("type"),
                "seance": seance,
                "daily": daily,
                "brfrd_strict": [r for r in brs if r.get("kind") == "strict"],
                "brfrd_soft": [r for r in brs if r.get("kind") != "strict"],
                "updated_at_msk": msk_now_iso(),
            }
            atomic_write_json(self.paths.match_row(row_no), doc)
            completed.add(row_no)
            write_progress(self.paths.match_progress, completed, extra={"last_row": row_no, "stage": "match"})
            rows_done += 1
            if seance["status"] == "unique":
                n_unique_seance += 1
            if daily["status"] == "unique":
                n_unique_daily += 1
            n_strict_brfrd += len(doc["brfrd_strict"])
        summary = {
            "stage": "match",
            "rows_this_run": rows_done,
            "rows_completed_total": len(completed),
            "unique_seance": n_unique_seance,
            "unique_daily": n_unique_daily,
            "brfrd_strict_this_batch": n_strict_brfrd,
            "stopped_early": bool(self.stop_flag["stop"]),
            "updated_at_msk": msk_now_iso(),
        }
        print(
            f"match done: rows={rows_done} seance_unique={n_unique_seance} "
            f"daily_unique={n_unique_daily} brfrd_strict={n_strict_brfrd}",
            flush=True,
        )
        return summary

    def _urls_for_match_doc(self, doc: dict) -> list[dict]:
        jobs = []
        seance = doc.get("seance") or {}
        if seance.get("status") == "unique":
            for u in seance.get("film_urls") or []:
                jobs.append({"url": u, "kind": "seance_film", "site": "seance"})
        daily = doc.get("daily") or {}
        if daily.get("status") == "unique":
            for u in daily.get("article_urls") or []:
                jobs.append({"url": u, "kind": "daily_article", "site": "afisha_daily"})
        return jobs

    def run_fetch(self) -> dict:
        self._load_robots_from_cache_or_none("seance", f"{SEANCE_BASE}/robots.txt") or self._fetch_robots(
            "seance", f"{SEANCE_BASE}/robots.txt"
        )
        self._load_robots_from_cache_or_none("afisha_daily", f"{DAILY_BASE}/robots.txt") or self._fetch_robots(
            "afisha_daily", f"{DAILY_BASE}/robots.txt"
        )

        work = self.load_rows()
        match_completed = self._scan_completed(self.paths.out / "match", self.paths.match_progress)
        fetch_completed = self._scan_completed(self.paths.out / "fetch", self.paths.fetch_progress)
        wanted = select_batch(len(work), set(), self.cfg.batch_size, self.cfg.start, self.cfg.end)
        batch = [r for r in wanted if r in match_completed and r not in fetch_completed]
        print(
            f"fetch batch: {len(batch)} rows "
            f"(matched={len(match_completed)}, fetch_done={len(fetch_completed)})",
            flush=True,
        )
        t0 = time.time()
        blockers = []
        rows_done = 0

        def run_job(job: dict) -> tuple[dict, FetchResult]:
            return job, self.fetcher.get(job["url"], kind="html")

        for row_no in batch:
            if self.stop_flag["stop"]:
                break
            doc = json.loads(self.paths.match_row(row_no).read_text(encoding="utf-8"))
            jobs = self._urls_for_match_doc(doc)
            fetched_pages: list[dict] = []
            review_jobs: list[dict] = []

            if jobs:
                with ThreadPoolExecutor(max_workers=2) as pool:
                    futs = [pool.submit(run_job, job) for job in jobs]
                    for fut in as_completed(futs):
                        job, res = fut.result()
                        rec = {
                            "url": res.url,
                            "status": res.status,
                            "blocked": res.blocked,
                            "error": res.error,
                            "cached": res.cached,
                            "kind": job["kind"],
                            "site": job["site"],
                            "path": res.path,
                        }
                        if res.blocked == "login_wall":
                            blockers.append({"row_no": row_no, "url": res.url, "blocker": "login_wall"})
                        fetched_pages.append(rec)
                        if job["kind"] == "seance_film" and res.status == 200 and not res.blocked and res.body:
                            parsed = parse_seance_film_page(res.url, res.body)
                            rec["film_title"] = parsed.get("film_title")
                            rec["articles"] = parsed.get("articles")
                            for art in parsed.get("articles") or []:
                                if art.get("class") == "exclude":
                                    continue
                                if art.get("class") in {"review", "candidate"}:
                                    review_jobs.append(
                                        {
                                            "url": art["url"],
                                            "kind": "seance_review",
                                            "site": "seance",
                                            "pre_class": art.get("class"),
                                            "pre_title": art.get("title"),
                                            "pre_author": art.get("author"),
                                            "pre_date": art.get("date"),
                                        }
                                    )

            if review_jobs and not self.stop_flag["stop"]:
                for job in review_jobs:
                    if self.stop_flag["stop"]:
                        break
                    _, res = run_job(job)
                    rec = {
                        "url": res.url,
                        "status": res.status,
                        "blocked": res.blocked,
                        "error": res.error,
                        "cached": res.cached,
                        "kind": job["kind"],
                        "site": job["site"],
                        "path": res.path,
                        "pre_class": job.get("pre_class"),
                        "pre_title": job.get("pre_title"),
                        "pre_author": job.get("pre_author"),
                        "pre_date": job.get("pre_date"),
                    }
                    if res.blocked == "login_wall":
                        blockers.append({"row_no": row_no, "url": res.url, "blocker": "login_wall"})
                    fetched_pages.append(rec)

            out_doc = {
                "row_no": row_no,
                "item_id": doc["item_id"],
                "title": doc["title"],
                "original_title": doc["original_title"],
                "year": doc["year"],
                "pages": fetched_pages,
                "updated_at_msk": msk_now_iso(),
            }
            atomic_write_json(self.paths.fetch_row(row_no), out_doc)
            fetch_completed.add(row_no)
            write_progress(
                self.paths.fetch_progress,
                fetch_completed,
                extra={"last_row": row_no, "stage": "fetch", "blockers": blockers},
            )
            rows_done += 1

        summary = {
            "stage": "fetch",
            "rows_this_run": rows_done,
            "rows_completed_total": len(fetch_completed),
            "network": {k: int(v) for k, v in self.stats.items() if str(k).startswith("network_")},
            "cache_hits": {k: int(v) for k, v in self.stats.items() if str(k).startswith("cache_hit_")},
            "blockers": blockers,
            "elapsed_s": round(time.time() - t0, 2),
            "stopped_early": bool(self.stop_flag["stop"]),
            "updated_at_msk": msk_now_iso(),
        }
        print(
            f"fetch done: rows={rows_done} network={summary['network']} "
            f"cache={summary['cache_hits']} blockers={len(blockers)} "
            f"elapsed={summary['elapsed_s']}s",
            flush=True,
        )
        return summary

    def _extract_from_fetch_doc(self, doc: dict) -> tuple[list[dict], list[dict]]:
        reviews: list[dict] = []
        candidates: list[dict] = []
        item_id = int(doc["item_id"])
        row_no = int(doc["row_no"])
        film_title = doc.get("title") or ""
        original = doc.get("original_title") or ""
        year = doc.get("year")
        film_norms = {
            normalize_title(strip_kion_suffix(film_title)),
            normalize_title(strip_kion_suffix(original)),
        }
        film_norms.discard("")

        for page in doc.get("pages") or []:
            url = page.get("url")
            if page.get("blocked") or page.get("status") != 200 or not page.get("path"):
                continue
            html_path = Path(page["path"])
            if not html_path.is_file():
                text = str(html_path).replace("\\", "/")
                marker = "/critics/"
                idx = text.find(marker)
                if idx >= 0:
                    local = self.paths.cache / text[idx + len(marker) :]
                    if local.is_file():
                        html_path = local
            html = html_path.read_text(encoding="utf-8", errors="replace")
            if looks_like_login_wall(url, page.get("status"), html):
                continue
            kind = page.get("kind")
            if kind == "seance_review":
                parsed = parse_seance_review(url, html)
                klass = page.get("pre_class") or classify_seance_article(
                    url, parsed.get("title") or page.get("pre_title") or ""
                )
                rec = {
                    "source": "seance",
                    "url": url,
                    "kion_item_id": item_id,
                    "row_no": row_no,
                    "film_title": film_title,
                    "original_title": original,
                    "year": year,
                    "critic_author": parsed.get("author") or page.get("pre_author"),
                    "date": parsed.get("date") or page.get("pre_date"),
                    "text": parsed.get("text") or "",
                    "word_count": parsed.get("word_count") or word_count(parsed.get("text") or ""),
                    "match_type": "seance_slug",
                    "is_fragment": False,
                    "page_title": parsed.get("title"),
                    "class": klass,
                }
                about = article_about_film(
                    film_title, original, rec.get("page_title") or page.get("pre_title") or "", url, rec["text"]
                )
                rec["about_film"] = about
                rec["would_auto_accept"] = bool(
                    klass == "review" and about and rec["text"] and rec["word_count"] >= 80
                )
                rec["cache_status"] = "ok" if rec["text"] else "missing"
                if rec["would_auto_accept"]:
                    reviews.append(rec)
                else:
                    rec["match_type"] = "seance_candidate" if about else "seance_other_film"
                    if klass == "exclude":
                        rec["match_type"] = "seance_excluded"
                    candidates.append(rec)
            elif kind == "daily_article":
                parsed = parse_daily_review(url, html)
                title = parsed.get("title") or ""
                klass = classify_daily_article(url, title)
                titled = normalize_title(title)
                if klass == "candidate" and any(n and n in titled for n in film_norms if len(n) >= 5):
                    if not DAILY_EXCLUDE.search(title):
                        klass = "review"
                rec = {
                    "source": "afisha_daily",
                    "url": url,
                    "kion_item_id": item_id,
                    "row_no": row_no,
                    "film_title": film_title,
                    "original_title": original,
                    "year": year,
                    "critic_author": parsed.get("author"),
                    "date": parsed.get("date"),
                    "text": parsed.get("text") or "",
                    "word_count": parsed.get("word_count") or word_count(parsed.get("text") or ""),
                    "match_type": "daily_slug",
                    "is_fragment": False,
                    "page_title": title,
                    "class": klass,
                }
                about = article_about_film(film_title, original, title, url, rec["text"])
                rec["about_film"] = about
                rec["would_auto_accept"] = bool(
                    klass == "review" and about and rec["text"] and rec["word_count"] >= 80
                )
                rec["cache_status"] = "ok" if rec["text"] else "missing"
                if rec["would_auto_accept"]:
                    reviews.append(rec)
                else:
                    rec["match_type"] = "daily_candidate" if about else "daily_other_film"
                    if klass == "exclude":
                        rec["match_type"] = "daily_excluded"
                    candidates.append(rec)
        return reviews, candidates

    def _collected_rows(self) -> list[int]:
        found: set[int] = set()
        for folder in (self.paths.out / "match", self.paths.out / "fetch"):
            if not folder.is_dir():
                continue
            for p in folder.glob("*.json"):
                if p.name == "progress.json":
                    continue
                try:
                    found.add(int(p.stem))
                except ValueError:
                    continue
        return sorted(found)

    def run_build(self, published: Optional[Path] = None) -> dict:
        work = self.load_rows()
        if self.cfg.start is not None or self.cfg.end is not None:
            wanted = select_batch(len(work), set(), self.cfg.batch_size, self.cfg.start, self.cfg.end)
        else:
            # Snapshot of everything already matched/fetched, so a later batch
            # does not overwrite critic_reviews.parquet with only the new slice.
            wanted = self._collected_rows()
            if not wanted:
                wanted = select_batch(len(work), set(), self.cfg.batch_size, self.cfg.start, self.cfg.end)
        reviews: list[dict] = []
        candidates: list[dict] = []
        n_fetch_docs = 0
        for row_no in wanted:
            fp = self.paths.fetch_row(row_no)
            if fp.is_file():
                n_fetch_docs += 1
                doc = json.loads(fp.read_text(encoding="utf-8"))
                r, c = self._extract_from_fetch_doc(doc)
                reviews.extend(r)
                candidates.extend(c)
            mp = self.paths.match_row(row_no)
            if mp.is_file():
                mdoc = json.loads(mp.read_text(encoding="utf-8"))
                for rec in mdoc.get("brfrd_strict") or []:
                    reviews.append(
                        {
                            "source": "brfrd",
                            "url": rec.get("url"),
                            "kion_item_id": rec.get("kion_item_id"),
                            "row_no": rec.get("row_no"),
                            "film_title": rec.get("film_title"),
                            "original_title": rec.get("original_title"),
                            "year": rec.get("year"),
                            "critic_author": rec.get("critic_author"),
                            "date": rec.get("date"),
                            "text": rec.get("text") or "",
                            "word_count": rec.get("word_count") or word_count(rec.get("text") or ""),
                            "match_type": rec.get("match_type") or "brfrd_quote+year",
                            "is_fragment": True,
                            "would_auto_accept": True,
                            "cache_status": "ok",
                        }
                    )
                for rec in mdoc.get("brfrd_soft") or []:
                    candidates.append(
                        {
                            "source": "brfrd",
                            "url": rec.get("url"),
                            "kion_item_id": rec.get("kion_item_id"),
                            "row_no": rec.get("row_no"),
                            "film_title": rec.get("film_title"),
                            "original_title": rec.get("original_title"),
                            "year": rec.get("year"),
                            "critic_author": rec.get("critic_author"),
                            "date": rec.get("date"),
                            "text": rec.get("text") or "",
                            "word_count": rec.get("word_count") or word_count(rec.get("text") or ""),
                            "match_type": rec.get("match_type") or "brfrd_quote",
                            "is_fragment": True,
                            "kind": "soft",
                            "would_auto_accept": False,
                            "cache_status": "ok",
                        }
                    )

        all_recs: list[dict] = []
        for rec in reviews:
            rec = dict(rec)
            rec.setdefault("would_auto_accept", True)
            all_recs.append(rec)
        for rec in candidates:
            rec = dict(rec)
            rec.setdefault("would_auto_accept", False)
            all_recs.append(rec)

        queue = [enrich_queue_record(rec) for rec in all_recs]
        # stable order
        queue.sort(key=lambda r: (int(r.get("row_no") or 0), str(r.get("source") or ""), str(r.get("url") or "")))
        # drop exact duplicates
        seen_ids = set()
        uniq_queue = []
        for rec in queue:
            if rec["case_id"] in seen_ids:
                continue
            seen_ids.add(rec["case_id"])
            uniq_queue.append(rec)
        queue = uniq_queue

        queue_cols = [
            "case_id", "source", "url", "kion_item_id", "row_no",
            "film_title", "original_title", "year", "page_title",
            "critic_author", "date", "word_count", "match_type",
            "is_fragment", "class", "about_film", "auto_flags",
            "snippet", "content_hash", "cache_status", "would_auto_accept",
        ]
        judge_queue = [rec for rec in queue if queue_disposition(rec) == JUDGE]
        qframe = pd.DataFrame(judge_queue)
        if len(qframe):
            ordered = [c for c in queue_cols if c in qframe.columns]
            extra = [c for c in qframe.columns if c not in ordered and c != "text"]
            # queue file is for review: no full text (it's in caches / candidates)
            qframe = qframe[ordered + extra]
        else:
            qframe = pd.DataFrame(columns=queue_cols)

        decisions_path = self.paths.manual_decisions
        write_root = self.paths.out
        if published is not None:
            published = Path(published)
            published.mkdir(parents=True, exist_ok=True)
            decisions_path = published / "manual_decisions.csv"
            write_root = published
        decisions = load_manual_decisions(decisions_path)
        n_local = append_local_decisions(queue, decisions, decisions_path)
        accepted, rejected, pending = apply_manual_gate(queue, decisions)
        if published is not None:
            old_reviews = write_root / "critic_reviews.parquet"
            if old_reviews.is_file():
                old = pd.read_parquet(old_reviews)
                if "case_id" in old.columns:
                    lost = set(old["case_id"].dropna().astype(str)) - {str(r["case_id"]) for r in accepted}
                    if lost:
                        sample = ", ".join(sorted(lost)[:5])
                        raise SystemExit(
                            f"publish refused: {len(lost)} accepted critic reviews would drop ({sample})"
                        )
        atomic_write_dataframe(self.paths.review_queue, qframe)

        cols = [
            "source", "url", "kion_item_id", "film_title", "original_title", "year",
            "critic_author", "date", "text", "word_count", "match_type", "is_fragment",
        ]
        frame = pd.DataFrame(accepted)
        if len(frame):
            ordered = [c for c in cols if c in frame.columns]
            extra = [c for c in frame.columns if c not in ordered]
            keep_extra = [c for c in extra if c in {"row_no", "page_title", "class", "about_film", "case_id", "gate_reason", "reviewed_at_msk"}]
            frame = frame[ordered + keep_extra].drop_duplicates(subset=["source", "url", "kion_item_id"], keep="first")
        else:
            frame = pd.DataFrame(columns=cols)

        # candidates.parquet: everything that is not accepted (pending + rejected)
        cand = pd.DataFrame(rejected + pending)
        if not len(cand):
            cand = pd.DataFrame(columns=cols)

        atomic_write_dataframe(write_root / "critic_reviews.parquet", frame)
        atomic_write_dataframe(write_root / "critic_reviews.csv", frame)
        atomic_write_dataframe(write_root / "candidates.parquet", cand)
        if published is None or not (write_root / "README.md").is_file():
            write_provenance_readme(write_root / "README.md")
        if published is not None:
            for name in ("match/progress.json", "fetch/progress.json"):
                src = self.paths.out / name
                if src.is_file():
                    dest = write_root / Path(name).name
                    dest.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
            atomic_write_dataframe(write_root / "review_queue.csv", qframe)

        by_source = Counter(frame["source"].tolist()) if len(frame) else Counter()
        n_titles = int(frame["kion_item_id"].nunique()) if len(frame) else 0
        titles = frame.groupby("kion_item_id")["film_title"].first().to_dict() if len(frame) else {}
        summary = {
            "stage": "build",
            "n_rows": len(wanted),
            "n_fetch_docs": n_fetch_docs,
            "n_queue": int(len(judge_queue)),
            "n_local_decisions": int(n_local),
            "n_reviews": int(len(frame)),
            "n_accepted": int(len(accepted)),
            "n_rejected": int(len(rejected)),
            "n_pending": int(len(pending)),
            "n_titles_with_reviews": n_titles,
            "by_source": dict(by_source),
            "n_candidates": int(len(cand)),
            "titles": {str(k): v for k, v in list(titles.items())[:80]},
            "updated_at_msk": msk_now_iso(),
        }
        atomic_write_json(write_root / "build_summary.json", summary)
        print(
            f"build done: reviews={len(frame)} titles={n_titles} "
            f"by_source={dict(by_source)} queue={len(judge_queue)} "
            f"accepted={len(accepted)} rejected={len(rejected)} pending={len(pending)}",
            flush=True,
        )
        return summary


def write_provenance_readme(path: Path) -> None:
    text = (
        "# Рецензии критиков (critic_reviews)\n\n"
        "Сбор для каталога рекомендаций Kion. Источники — только редакционные рецензии, "
        "без новостей, интервью и пользовательских отзывов.\n\n"
        "## Происхождение и допущения\n\n"
        "- Допущение, которое нужно явно держать в отчёте по данным: **«публичны, как отзывы Кинопоиска»**. "
        "Оно означает только то, что страницы открыты в вебе без логина. Это **не** лицензия копировать тексты "
        "в любой другой проект и не утверждение, что условия сайтов равны условиям отзывов Кинопоиска.\n"
        "- Правовой режим для этого датасета, по решению владельца: **«личное некоммерческое использование "
        "по решению владельца датасета»**. Полные тексты Сеанса и Афиши Daily используются только в этом "
        "личном некоммерческом исследовании. Пользовательские отзывы на www.afisha.ru не собирались.\n"
        "- Сеанс (seance.ru): указатель `/films/{slug}/` и статьи-рецензии. Отдельной лицензии на перепечатку "
        "на сайте нет; в подвале «© Seance». Роботам закрыты поиск, `/wp-`, `*/feed` и `*/rss`.\n"
        "- Афиша Daily, только рубрика «Кино» (`daily.afisha.ru/cinema/…`). Условия Афиши описывают контент как "
        "результат интеллектуальной деятельности и ограничивают сервис личным некоммерческим использованием. "
        "Страницы www.afisha.ru не запрашивались (пользовательские отзывы и риск стены Сбер ID).\n"
        "- BRFRD#1 (зеркало `iggy12345/brfrd-ipa`): короткие фрагменты (медиана ~238, максимум 252 символа), "
        "лицензия Unknown. Кандидаты отбираются строгим сопоставлением (цитата-название + год из URL ±1, "
        "однозначные относительно каталога Kion, достаточно отличительные цитаты). Полные страницы по URL из BRFRD не докачивались.\n"
        "- В `critic_reviews` попадают тексты с решением `accept` и совпадающим хэшем содержимого. "
        "Совпадение цитаты и года на одну карточку принимается локально. "
        "Чужой фильм, исключённый жанр, несовпадение года и жёсткий флаг отклоняются локально. "
        "В `review_queue.csv` только сомнительные. Отклонённые и непроверенные случаи пишутся в `candidates.parquet`.\n"
        "- Критики здесь дополнительный текстовый источник для части фильмов. Основное покрытие каталога дают "
        "отзывы Кинопоиска и описания Kion. Смещение к классике и фестивальному кино; выводы по критикам — "
        "исследовательские, с широкими интервалами, без переноса на весь каталог. Отдельное применение — "
        "атлас эстетик (лексика для подписей кластеров и золотых списков).\n\n"
        "## Как воспроизвести\n\n"
        "См. команды в `/workspace/kp/README.md` (раздел «Рецензии критиков»). "
        "Скрипт: `/workspace/kp/scripts/critics_collect.py`. "
        "Кэш HTML: `/workspace/kp/raw/critics/{seance,afisha_daily}/`.\n"
    )
    atomic_write_text(path, text)


def add_shared_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--worklist", type=Path, default=DEFAULT_WORKLIST)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--brfrd", type=Path, default=DEFAULT_BRFRD)
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH)
    p.add_argument("--start", type=int, default=None, help="1-based worklist row_no, inclusive")
    p.add_argument("--end", type=int, default=None, help="1-based worklist row_no, inclusive")
    p.add_argument(
        "--interval",
        type=float,
        default=DEFAULT_INTERVAL,
        help="seconds between requests to the same site (default 2.5, must be 2-3)",
    )
    p.add_argument("--year-tol", type=int, default=YEAR_TOL)
    p.add_argument("--offline", action="store_true", help="never open the network; uncached URLs are skipped")
    p.add_argument("--ua", default=UA, help="User-Agent string")


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.split("Usage:")[0].strip(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name, help_ in (
        ("index", "fetch robots.txt and sitemaps, build local URL indexes"),
        ("match", "match worklist rows to Seance / Daily / BRFRD (no review-page fetch)"),
        ("fetch", "download matched pages into the HTML cache"),
        ("build", "parse caches and write critic_reviews.parquet"),
        ("publish", "refresh published critic tables; local accept only quote+year, never drop an accepted review"),
    ):
        sp = sub.add_parser(name, help=help_)
        add_shared_args(sp)
        if name == "publish":
            sp.add_argument(
                "--published",
                type=Path,
                default=ROOT / "dataset" / "critics",
                help="published critic tables (default dataset/critics)",
            )
    return parser.parse_args(argv)


def cfg_from_args(args: argparse.Namespace) -> CollectConfig:
    if args.batch_size <= 0:
        raise SystemExit("--batch-size must be a positive integer")
    interval = float(args.interval)
    if interval < 2.0 or interval > 3.5:
        raise SystemExit("--interval must be in [2, 3.5] seconds (1 request per 2-3 s per site)")
    return CollectConfig(
        out=args.out,
        cache=args.cache,
        worklist=args.worklist,
        brfrd=args.brfrd,
        batch_size=args.batch_size,
        start=args.start,
        end=args.end,
        interval=interval,
        year_tol=args.year_tol,
        offline=args.offline,
        user_agent=args.ua,
    )


def main(argv: Optional[list[str]] = None, fetcher: Optional[CachedFetcher] = None) -> dict:
    global TITLE_CLEANUP
    args = parse_args(argv)
    TITLE_CLEANUP = not getattr(args, "no_title_cleanup", False)
    cfg = cfg_from_args(args)
    collector = CriticCollector(cfg, fetcher=fetcher)
    install_signal_handlers(collector.stop_flag)
    try:
        if args.cmd == "index":
            return collector.run_index()
        if args.cmd == "match":
            return collector.run_match()
        if args.cmd == "fetch":
            return collector.run_fetch()
        if args.cmd == "build":
            return collector.run_build()
        if args.cmd == "publish":
            return collector.run_build(published=args.published)
    except CollectStop as exc:
        print(str(exc), flush=True)
        raise SystemExit(int(getattr(exc, "exit_code", 5)))
    except KeyboardInterrupt:
        collector.stop_flag["stop"] = True
        print("interrupted; state written for completed rows", flush=True)
        return {"stopped": True}
    raise SystemExit(f"unknown command: {args.cmd}")


if __name__ == "__main__":
    main()
