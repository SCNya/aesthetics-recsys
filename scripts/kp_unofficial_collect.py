#!/usr/bin/env python3
"""Collect Kinopoisk reviews for the Kion catalog via the unofficial API.

Stages (separate resumable subcommands):

  worklist  write the fixed ordered CSV of Kion catalog items
  match     Kion item -> Kinopoisk id (search-by-keyword, year +/-1)
  reviews   page through reviews for uniquely matched ids
  film-cards  fetch missing GET /api/v2.2/films/{id} cards and join ratings
  build     metadata, stratified text sample, author-hash pairs, audits
  estimate  print request-count estimates without calling the API

The API token is read from /workspace/kp/.kp_token and is never printed
or written to logs or outputs. Author names are hashed with HMAC-SHA256
and the salt in /workspace/kp/.salt; the raw name is never stored in
this command's outputs.

Already-fetched search pages, film matches, review pages and 404s are
cached and never requested again. Ctrl+C finishes the current worklist
row, writes state atomically, and exits.

Worklist order (deterministic, no sampling): items that appear in
Kion interactions, sorted by item_id ascending, row_no = 1..N.
Default path: dataset/kion/worklist.csv

Usage:

  /workspace/kp/venv/bin/python /workspace/kp/scripts/kp_unofficial_collect.py worklist

  /workspace/kp/venv/bin/python /workspace/kp/scripts/kp_unofficial_collect.py estimate

  /workspace/kp/venv/bin/python /workspace/kp/scripts/kp_unofficial_collect.py match \
      --batch-size 100 --rate 5 --out dataset/raw/unofficial_collect

  /workspace/kp/venv/bin/python /workspace/kp/scripts/kp_unofficial_collect.py reviews \
      --batch-size 100 --rate 5 --out dataset/raw/unofficial_collect

  /workspace/kp/venv/bin/python /workspace/kp/scripts/kp_unofficial_collect.py build \
      --out dataset/raw/unofficial_collect

  /workspace/kp/venv/bin/python /workspace/kp/scripts/kp_unofficial_collect.py publish \
      --out dataset/raw/unofficial_collect --published dataset/kinopoisk

  # later batches: --batch-size 1000
  # explicit slice: --start 1 --end 100
  # estimates only:  --estimate-only
"""
from __future__ import annotations

import argparse
import os
import hashlib
import hmac
import json
import math
import html
import random
import re
import signal
import sys
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Optional

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
from kion_titles import clean_kion_title, combine_title_and_original, report_worklist_cleanup
from collect_utils import (
    EXIT_AUTH,
    EXIT_CIRCUIT,
    EXIT_OK,
    EXIT_QUOTA,
    AuthDenied,
    CircuitOpen,
    CollectStop,
    GracefulStop,
    QuotaExhausted,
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
from kp_collect.split_config import load_split_config
from kp_collect.worklist import item_view_counts, row_order_by_views
from kp_collect.worklist import select_batch as select_batch_prioritized
from zoneinfo import ZoneInfo

try:
    from http_client import QuotaExceeded
except ImportError:
    QuotaExceeded = QuotaExhausted

import pandas as pd

ROOT = resolve_project_root()
sys.path.insert(0, str(ROOT))

MSK = ZoneInfo("Europe/Moscow")
DEFAULT_WORKLIST = ROOT / "dataset" / "kion" / "worklist.csv"
DEFAULT_KION_KEY = ROOT / "dataset" / "kion" / "item_matching_key.parquet"
DEFAULT_KION_INTER = ROOT / "dataset" / "kion" / "interactions.parquet"
DEFAULT_OUT = ROOT / "dataset" / "raw" / "unofficial_collect"
DEFAULT_KLEMIN = ROOT / "dataset" / "raw" / "ext_datasets" / "klemin_resolve"
TOKEN_PATH = ROOT / ".kp_token"
SALT_PATH = ROOT / ".salt"

MAX_RATE = 10.0
DEFAULT_RATE = 5.0
YEAR_TOL = 1
SEARCH_PAGE_CAP = 2
REVIEW_PAGE_SIZE = 20
DEFAULT_BATCH = 100
# No local cap by default: a 1000-item batch must not be stopped by an
# internal number. The live unofficial-API limit (500 vs 1,000,000) is
# discovered from 402/429 and quota headers/endpoint, logged to quota_log.
DEFAULT_DAILY_BUDGET = None
# Time split of *reviews*, read from dataset/split_config.json so it stays
# the same boundary Kion uses. train = date < val_start; val = [val_start,
# train_end]; test = date > train_end. Pairs and text vectors use train only.
_SPLIT = load_split_config()
VAL_START = _SPLIT["val_start"]  # inclusive
TRAIN_END = _SPLIT["train_end"]  # inclusive; later reviews are the test set
PAIR_SEED = 20210822
VAL_BOUNDARY_NOTE = (
    f"shared with Kion via {_SPLIT['path'].name}: "
    f"val = [VAL_START, TRAIN_END] = {VAL_START.isoformat()}..{TRAIN_END.isoformat()}; "
    "train = date < VAL_START; test = date > TRAIN_END. "
    "val_start is 90% of the Kion public window, not a review-calendar cut. "
    "Pairs and text vectors use train only."
)
KEEP_AUTHOR_COLS = frozenset({"author_hash", "author_score", "author_score_source", "author_is_anonymous"})
# Service / placeholder logins: keep the review, drop the hash, exclude from pairs.
PLACEHOLDER_AUTHOR_NORMALIZED = frozenset(
    {
        "кинопоиск",
        "kinopoisk",
        "кинопоиск.ру",
        "кинопоиск.ru",
        "kinopoisk.ru",
        "kinopoisk.ру",
    }
)
# Casings seen in the unofficial API (exact strings) plus obvious variants,
# used to blank already-stored hashes when the raw author name is no longer kept.
PLACEHOLDER_AUTHOR_EXACT = (
    "Кинопоиск",
    "КиноПоиск",
    "кинопоиск",
    "KINOPOISK",
    "Kinopoisk",
    "kinopoisk",
    "Кинопоиск.ру",
    "kinopoisk.ru",
)
TEXTS_MIN = 30
TEXTS_MAX = 50
PAIR_CAP = 50
MIN_TEXT_CHARS = 400

# Planning numbers for estimates (see notes/api_probe_report.md).
PLAN_MATCH_PER_ITEM = 1.15
PLAN_MATCH_RATE = 0.80
PLAN_REVIEW_PAGES = 2.0
PLAN_FULL_MATCH_REQ = 18_062
PLAN_FULL_REVIEW_REQ = 28_271
PLAN_FULL_TOTAL = 46_333

PUNCT_RE = re.compile(r"[^\w\s]+", flags=re.UNICODE)
SPACE_RE = re.compile(r"\s+")
YEAR_SPAN_RE = re.compile(r"^(\d{4})(?:\s*[-–—]\s*(\d{4}))?$")
# 401/402/403 must NOT be treated as a completed empty result.
TERMINAL_HTTP = {200, 404, 400}
AUTH_STOP_HTTP = {401, 403}
QUOTA_STOP_HTTP = {402}
UNIQUE_MATCH_PREFIXES = ("title_norm+year", "title_orig_norm+year", "klemin_cache", "canonical_twin", "title+year", "orig+year", "manual")


def parse_kp_years(v) -> Optional[tuple[int, int]]:
    """Parse a Kinopoisk year, which may be an int or a string like '1999' / '2019-2022'."""
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    if isinstance(v, int):
        return (v, v) if 1870 <= v <= 2030 else None
    s = str(v).strip()
    if not s or s.lower() in {"nan", "none", "null"}:
        return None
    m = YEAR_SPAN_RE.match(s)
    if m:
        y1 = int(m.group(1))
        y2 = int(m.group(2)) if m.group(2) else y1
        if y2 < y1:
            y1, y2 = y2, y1
        if 1870 <= y1 <= 2030 and 1870 <= y2 <= 2030:
            return y1, y2
    y = year_to_int(s)
    return (y, y) if y is not None else None


def year_compatible(kp_years: Optional[tuple[int, int]], kion_year: Optional[int], tol: int = YEAR_TOL) -> bool:
    if kion_year is None or kp_years is None:
        return False
    y1, y2 = kp_years
    return not (y2 < kion_year - tol or y1 > kion_year + tol)


def year_exact(kp_years: Optional[tuple[int, int]], kion_year: Optional[int]) -> bool:
    if kion_year is None or kp_years is None:
        return False
    y1, y2 = kp_years
    return y1 <= kion_year <= y2


def load_salt(path: Path = SALT_PATH) -> bytes:
    if not path.is_file():
        raise FileNotFoundError(f"salt file not found: {path}")
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"salt file is empty: {path}")
    try:
        return bytes.fromhex(text)
    except ValueError:
        return text.encode("utf-8")


def dataset_salt_path(root: Path) -> Path:
    return Path(root) / "dataset" / "author_hash_salt.txt"


def resolve_salt_path(explicit: Optional[Path], root: Path) -> Path:
    """Corpus salt wins over a drifted local .salt unless the user passed --salt."""
    if explicit is not None:
        return Path(explicit)
    dataset = dataset_salt_path(root)
    if dataset.is_file():
        return dataset
    return Path(root) / ".salt"


def align_local_salt(canonical: Path, root: Path) -> str:
    """Copy the corpus salt onto root/.salt. Does not print the secret.

    Returns 'same', 'copied', or 'rewrote'.
    """
    local = Path(root) / ".salt"
    if not Path(canonical).is_file():
        return "same"
    try:
        if Path(canonical).resolve() == local.resolve():
            return "same"
    except OSError:
        pass
    text = Path(canonical).read_text(encoding="utf-8")
    if local.is_file() and local.read_text(encoding="utf-8") == text:
        return "same"
    action = "rewrote" if local.is_file() else "copied"
    local.write_text(text, encoding="utf-8")
    try:
        local.chmod(0o600)
    except OSError:
        pass
    return action


def normalize_author_name(name: str) -> str:
    ident = unicodedata.normalize("NFKC", str(name)).strip().casefold().replace("ё", "е")
    return re.sub(r"\s+", " ", ident)


def is_placeholder_author(name: Optional[str]) -> bool:
    """True for service / anonymous Kinopoisk logins such as «Кинопоиск»."""
    if name is None or (isinstance(name, float) and pd.isna(name)):
        return False
    ident = str(name).strip()
    if not ident:
        return False
    return normalize_author_name(ident) in PLACEHOLDER_AUTHOR_NORMALIZED


def _hmac_author(salt: bytes, ident: str) -> str:
    return hmac.new(salt, ident.encode("utf-8"), hashlib.sha256).hexdigest()


def placeholder_author_hashes(salt: bytes) -> set[str]:
    """Hashes of known placeholder spellings, for already-stored review rows.

    Includes the legacy ``name:`` prefix from the official client. A stored
    hash of the service nick must clear on rebuild, not become one author.
    """
    out: set[str] = set()
    for raw in PLACEHOLDER_AUTHOR_EXACT:
        ident = str(raw).strip()
        if not ident:
            continue
        out.add(_hmac_author(salt, ident))
        out.add(_hmac_author(salt, f"name:{ident}"))
    return out


def hash_author_name(salt: bytes, name: Optional[str]) -> Optional[str]:
    """HMAC-SHA256(salt, stripped name). Empty and placeholder names are None."""
    if name is None or (isinstance(name, float) and pd.isna(name)):
        return None
    ident = str(name).strip()
    if not ident:
        return None
    if is_placeholder_author(ident):
        return None
    return _hmac_author(salt, ident)


def author_hash_present(value: Any) -> bool:
    """False for None, NaN and blank. NaN is truthy, so a bare `if hash` is not enough."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return False
    if isinstance(value, str) and not value.strip():
        return False
    return True


def drop_raw_author_columns(frame: pd.DataFrame) -> pd.DataFrame:
    drop = [c for c in frame.columns if "author" in c.lower() and c not in KEEP_AUTHOR_COLS]
    return frame.drop(columns=drop) if drop else frame


def parse_review_date(value: Any) -> Optional[date]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    s = str(value).strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(s).date()
    except ValueError:
        pass
    try:
        return datetime.strptime(s[:10], "%Y-%m-%d").date()
    except ValueError:
        return None


def split_of_date(d: Optional[date]) -> str:
    """Time split of a review date: train / val / test.

    val is the latest pre-cutoff window [VAL_START, TRAIN_END];
    test is strictly after TRAIN_END; train is strictly before VAL_START.
    """
    if d is None:
        return "unknown"
    if d > TRAIN_END:
        return "test"
    if d >= VAL_START:
        return "val"
    return "train"


def is_unique_match(status: str) -> bool:
    if not status:
        return False
    if "ambiguous" in status or "mismatch" in status or "no_year" in status:
        return False
    return status.startswith(UNIQUE_MATCH_PREFIXES)


def manual_override_paths(
    root: Optional[Path] = None,
    worklist: Optional[Path] = None,
    out: Optional[Path] = None,
) -> list[Path]:
    """Places a hand-written kp override is allowed to live. First existing file wins."""
    paths: list[Path] = []
    if out is not None:
        paths.append(Path(out) / "manual_kp_overrides.csv")
    if worklist is not None:
        paths.append(Path(worklist).parent.parent / "kinopoisk" / "manual_kp_overrides.csv")
    if root is not None:
        root = Path(root)
        paths.append(root / "dataset" / "kinopoisk" / "manual_kp_overrides.csv")
        paths.append(root / "data" / "kinopoisk" / "manual_kp_overrides.csv")
    seen: set[str] = set()
    ordered: list[Path] = []
    for path in paths:
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        ordered.append(path)
    return ordered


def manual_hold_paths(
    root: Optional[Path] = None,
    worklist: Optional[Path] = None,
    out: Optional[Path] = None,
) -> list[Path]:
    """Places a hold file is allowed to live. First existing file wins."""
    paths: list[Path] = []
    if out is not None:
        paths.append(Path(out) / "manual_kp_holds.csv")
    if worklist is not None:
        paths.append(Path(worklist).parent.parent / "kinopoisk" / "manual_kp_holds.csv")
    if root is not None:
        root = Path(root)
        paths.append(root / "dataset" / "kinopoisk" / "manual_kp_holds.csv")
        paths.append(root / "data" / "kinopoisk" / "manual_kp_holds.csv")
    seen: set[str] = set()
    ordered: list[Path] = []
    for path in paths:
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        ordered.append(path)
    return ordered


def load_manual_kp_overrides(*paths: Path) -> dict[int, dict]:
    """row_no -> override. The first existing file is the source; later files are ignored."""
    for path in paths:
        if path is None or not Path(path).is_file():
            continue
        frame = pd.read_csv(path)
        overrides: dict[int, dict] = {}
        for rec in frame.to_dict("records"):
            row_no = _item_int(rec.get("row_no"))
            kp_id = _item_int(rec.get("kp_id"))
            if row_no is None or kp_id is None:
                continue
            overrides[row_no] = {
                "row_no": row_no,
                "item_id": _item_int(rec.get("item_id")),
                "kp_id": kp_id,
                "kp_name_ru": _csv_text(rec.get("kp_name_ru")),
                "kp_name_original": _csv_text(rec.get("kp_name_original")),
                "kp_year": _year_int(rec.get("kp_year")),
                "kp_type": _csv_text(rec.get("kp_type")),
                "rejected_kp_id": _item_int(rec.get("rejected_kp_id")),
                "reason": _csv_text(rec.get("reason")),
                "reviewed_at_msk": _csv_text(rec.get("reviewed_at_msk")),
            }
        return overrides
    return {}


def _csv_text(value: Any) -> Optional[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    return text or None


def apply_manual_kp_override(doc: dict, overrides: dict[int, dict]) -> dict:
    """Replace an automatic match when a hand decision exists for this row_no.

    The search JSON is left as evidence. This file is what a restart reads,
    so a later match/build cannot put the rejected kp_id back.
    """
    if not doc or not overrides:
        return doc
    row_no = _item_int(doc.get("row_no"))
    ov = overrides.get(row_no) if row_no is not None else None
    if ov is None:
        return doc
    item = _item_int(doc.get("item_id"))
    if ov.get("item_id") is not None and item is not None and int(ov["item_id"]) != item:
        return doc
    out = dict(doc)
    out["kp_id"] = int(ov["kp_id"])
    out["kp_name_ru"] = ov.get("kp_name_ru")
    out["kp_name_original"] = ov.get("kp_name_original")
    out["kp_year"] = ov.get("kp_year")
    out["kp_type"] = ov.get("kp_type") or out.get("kp_type")
    out["match_type"] = "manual"
    out["unique"] = True
    out["source"] = "manual"
    out["reason"] = ov.get("reason")
    out["terminal"] = True
    out["manual_override"] = True
    if ov.get("rejected_kp_id") is not None:
        out["rejected_kp_id"] = int(ov["rejected_kp_id"])
    return out


def rejected_kp_ids_from_overrides(overrides: dict[int, dict]) -> set[int]:
    out: set[int] = set()
    for ov in overrides.values():
        kp = ov.get("rejected_kp_id")
        if kp is not None:
            out.add(int(kp))
    return out


def filter_reviews_against_matches(
    rows: list[dict],
    matches: list[dict],
    rejected: set[int],
) -> list[dict]:
    """Drop reviews of a rejected film, and reviews whose kp_id is not the current match."""
    by_item: dict[int, int] = {}
    for match in matches:
        if not (match.get("unique") or is_unique_match(str(match.get("match_type") or ""))):
            continue
        item = _item_int(match.get("item_id"))
        kp = _item_int(match.get("kp_id"))
        if item is None or kp is None:
            continue
        by_item[item] = kp
    kept: list[dict] = []
    for rec in rows:
        kp = _item_int(rec.get("kp_id"))
        if kp is not None and kp in rejected:
            continue
        item = _item_int(rec.get("kion_item_id"))
        expected = by_item.get(item) if item is not None else None
        if expected is not None and kp is not None and kp != expected:
            continue
        kept.append(rec)
    return kept


# ---------------------------------------------------------------------------
# Worklist
# ---------------------------------------------------------------------------

WORKLIST_COLUMNS = ["row_no", "item_id", "title", "original_title", "year", "type"]
WORKLIST_ORDER = (
    "Fixed recommendation catalog: Kion items that appear in interactions.parquet "
    "(15,706 rows). row_no is assigned by item_id ascending (stable, no sampling) "
    "and never rewritten. Processing of unfinished rows follows descending Kion "
    "view count, tie-broken by item_id. --start/--end still uses a row_no window "
    "(e.g. rematch of 1–200). A 'batch of next N' is the N highest-view unfinished "
    "items, which need not be row 201+. type is Kion content_type (film|series). "
    "original_title is Kion title_orig (empty if missing)."
)


def build_worklist_frame(key_path: Path, interactions_path: Path) -> pd.DataFrame:
    key = pd.read_parquet(key_path)
    inter = pd.read_parquet(interactions_path, columns=["item_id"])
    catalog = set(inter["item_id"].astype(int).unique())
    sub = key[key["item_id"].isin(catalog)].copy()
    if sub["item_id"].duplicated().any():
        raise RuntimeError("item_matching_key has duplicate item_id values")
    sub["item_id"] = sub["item_id"].astype(int)
    sub = sub.sort_values("item_id", kind="mergesort").reset_index(drop=True)
    sub.insert(0, "row_no", range(1, len(sub) + 1))
    orig = sub["title_orig"]
    orig = orig.where(
        orig.notna()
        & (orig.astype(str).str.strip() != "")
        & (~orig.astype(str).str.lower().isin(["nan", "none"])),
        "",
    )
    years = sub["year"].apply(lambda v: year_to_int(v))
    out = pd.DataFrame(
        {
            "row_no": sub["row_no"].astype(int),
            "item_id": sub["item_id"].astype(int),
            "title": sub["title"].fillna("").astype(str),
            "original_title": orig.astype(str),
            "year": years,
            "type": sub["content_type"].astype(str),
        }
    )
    return out


def write_worklist(
    path: Path = DEFAULT_WORKLIST,
    key_path: Path = DEFAULT_KION_KEY,
    interactions_path: Path = DEFAULT_KION_INTER,
) -> dict:
    frame = build_worklist_frame(key_path, interactions_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    # Year as a nullable integer so the CSV has 2006, not 2006.0
    out = frame.copy()
    out["year"] = out["year"].astype("Int64")
    out.to_csv(tmp, index=False, encoding="utf-8")
    tmp.replace(path)
    meta = {
        "path": str(path),
        "n_rows": int(len(frame)),
        "n_films": int((frame["type"] == "film").sum()),
        "n_series": int((frame["type"] == "series").sum()),
        "item_id_min": int(frame["item_id"].min()) if len(frame) else None,
        "item_id_max": int(frame["item_id"].max()) if len(frame) else None,
        "order": "item_id ascending",
        "universe": "Kion items present in interactions (fixed recommendation catalog)",
        "row_no": "1-based position in this order",
        "columns": WORKLIST_COLUMNS,
        "generated_at_msk": msk_now_iso(),
        "sources": [str(key_path), str(interactions_path)],
        "rule": WORKLIST_ORDER,
    }
    atomic_write_json(path.with_suffix(".meta.json"), meta)
    return meta


def load_worklist(path: Path = DEFAULT_WORKLIST) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            f"worklist not found: {path}. Run the 'worklist' subcommand first."
        )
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
    order: Optional[list[int]] = None,
) -> list[int]:
    """Return unprocessed row_no values for this run.

    Explicit --start/--end still uses a row_no window (so rematch of 1–200
    and resume keys stay stable). Otherwise the next batch follows `order`
    (descending Kion views, tie-broken by item_id) when provided, else 1..N.
    Already-completed row_nos are skipped.
    """
    return select_batch_prioritized(n_rows, completed, batch_size, start, end, order=order)


def raise_if_http_must_stop(status, context: str) -> None:
    """401/403 abort the run without marking the film complete; 402 is quota."""
    try:
        status_i = int(status)
    except (TypeError, ValueError):
        return
    if status_i in AUTH_STOP_HTTP:
        raise AuthDenied(
            f"HTTP {status_i} {context}: not marking progress complete",
            status=status_i,
        )
    if status_i in QUOTA_STOP_HTTP:
        raise QuotaExceeded(f"quota exhausted, continue tomorrow (HTTP 402 {context})")


# ---------------------------------------------------------------------------
# Search matching
# ---------------------------------------------------------------------------


def _film_id(film: dict) -> Optional[int]:
    for key in ("filmId", "kinopoiskId", "film_id", "id"):
        if film.get(key) is not None:
            try:
                return int(film[key])
            except (TypeError, ValueError):
                continue
    return None


def extract_search_films(body: Any) -> list[dict]:
    if not isinstance(body, dict):
        return []
    films = body.get("films") or body.get("items") or []
    if not isinstance(films, list):
        return []
    out = []
    for film in films:
        if not isinstance(film, dict):
            continue
        fid = _film_id(film)
        if fid is None:
            continue
        name_ru = film.get("nameRu") or film.get("name")
        name_en = film.get("nameEn")
        name_orig = film.get("nameOriginal")
        years = parse_kp_years(film.get("year") if film.get("year") is not None else film.get("startYear"))
        out.append(
            {
                "kp_id": fid,
                "name_ru": name_ru,
                "name_en": name_en,
                "name_original": name_orig,
                "year": years[0] if years else None,
                "year_end": years[1] if years else None,
                "type": film.get("type"),
                "years": years,
            }
        )
    return out


def search_pages_count(body: Any) -> Optional[int]:
    if not isinstance(body, dict):
        return None
    for key in ("pagesCount", "totalPages"):
        if body.get(key) is not None:
            try:
                return int(body[key])
            except (TypeError, ValueError):
                pass
    return None


def _title_hit(film: dict, norm: str) -> bool:
    if not norm:
        return False
    for field in ("name_ru", "name_en", "name_original"):
        if normalize_title(film.get(field)) == norm:
            return True
    return False


def _dedupe_films(films: list[dict]) -> list[dict]:
    seen: set[int] = set()
    out: list[dict] = []
    for f in films:
        if f["kp_id"] in seen:
            continue
        seen.add(f["kp_id"])
        out.append(f)
    return out


def classify_candidates(
    films: list[dict],
    title: str,
    original_title: str,
    kion_year: Optional[int],
    year_tol: int = YEAR_TOL,
) -> tuple[list[dict], str]:
    """Pick a unique KP film from search hits, or explain why not."""
    title_norm = normalize_title(title)
    orig_norm = normalize_title(original_title)
    if not title_norm and not orig_norm:
        return [], "no_title"
    if kion_year is None:
        titled = [f for f in films if _title_hit(f, title_norm) or _title_hit(f, orig_norm)]
        if not titled:
            return [], "kion_no_year"
        if len({f["kp_id"] for f in titled}) == 1:
            return _dedupe_films(titled), "title_only_no_year"
        return _dedupe_films(titled), "title_only_no_year_ambiguous"

    def level(label_exact, label_pm1, norm: str) -> Optional[tuple[list[dict], str]]:
        if not norm:
            return None
        exact, pm1 = [], []
        for film in films:
            if not _title_hit(film, norm):
                continue
            years = film.get("years")
            if year_exact(years, kion_year):
                exact.append(film)
            elif year_compatible(years, kion_year, year_tol):
                pm1.append(film)
        exact = _dedupe_films(exact)
        pm1 = _dedupe_films(pm1)
        if exact:
            if len(exact) == 1:
                return exact, label_exact
            return exact, label_exact + "_ambiguous"
        if pm1:
            if len(pm1) == 1:
                return pm1, label_pm1
            return pm1, label_pm1 + "_ambiguous"
        return None

    # Prefer the Kion Russian title, then the original title; exact year, then +/-1.
    for args in (
        ("title+year", "title+year_pm1", title_norm),
        ("orig+year", "orig+year_pm1", orig_norm if orig_norm != title_norm else ""),
    ):
        hit = level(*args)
        if hit is not None:
            return hit

    titled = _dedupe_films(
        [f for f in films if _title_hit(f, title_norm) or _title_hit(f, orig_norm)]
    )
    if titled:
        return titled, "title_only_year_mismatch"
    if films:
        return [], "no_title_in_results"
    return [], "empty_search"


def load_klemin_kion_map(klemin_dir: Path) -> dict[int, dict]:
    """Invert unique Klemin->Kion matches so match() can skip a search."""
    path = Path(klemin_dir) / "klemin_kion_films.parquet"
    if not path.is_file():
        return {}
    frame = pd.read_parquet(path)
    if "unique_year_match" not in frame.columns:
        return {}
    frame = frame[frame["unique_year_match"] & frame["kion_item_id"].notna()]
    mapping: dict[int, list[dict]] = defaultdict(list)
    for row in frame.itertuples(index=False):
        kid = int(row.kion_item_id)
        mapping[kid].append(
            {
                "kp_id": int(row.kp_id),
                "name_ru": None if pd.isna(getattr(row, "name_ru", None)) else row.name_ru,
                "name_en": None if pd.isna(getattr(row, "name_en", None)) else getattr(row, "name_en", None),
                "name_original": None if pd.isna(getattr(row, "name_original", None)) else row.name_original,
                "year": year_to_int(getattr(row, "year", None)),
                "type": None if pd.isna(getattr(row, "type", None)) else getattr(row, "type", None),
                "klemin_match_type": getattr(row, "match_type", None),
            }
        )
    out: dict[int, dict] = {}
    for kid, films in mapping.items():
        uniq = {f["kp_id"] for f in films}
        if len(uniq) == 1:
            rec = dict(films[0])
            rec["source"] = "klemin_cache"
            out[kid] = rec
    return out


def klemin_agrees(rec: dict, title: str, original_title: str, kion_year: Optional[int], year_tol: int) -> bool:
    films = [
        {
            "kp_id": rec["kp_id"],
            "name_ru": rec.get("name_ru"),
            "name_en": rec.get("name_en"),
            "name_original": rec.get("name_original"),
            "year": rec.get("year"),
            "years": (rec["year"], rec["year"]) if rec.get("year") is not None else None,
        }
    ]
    hits, status = classify_candidates(films, title, original_title, kion_year, year_tol)
    return bool(hits) and is_unique_match(status)


# ---------------------------------------------------------------------------
# Review parsing (no raw author name in the returned row)
# ---------------------------------------------------------------------------


def iter_review_items(body: Any) -> list[dict]:
    if not isinstance(body, dict):
        return []
    for key in ("items", "reviews", "itemsList"):
        val = body.get(key)
        if isinstance(val, list):
            return [x for x in val if isinstance(x, dict)]
    return []


def review_total_pages(body: Any) -> tuple[Optional[int], Optional[int]]:
    if not isinstance(body, dict):
        return None, None
    total = body.get("total")
    if total is None:
        total = body.get("reviewAllCount")
    pages = body.get("totalPages")
    if pages is None:
        pages = body.get("pagesCount")
    try:
        total_i = int(total) if total is not None else None
    except (TypeError, ValueError):
        total_i = None
    try:
        pages_i = int(pages) if pages is not None else None
    except (TypeError, ValueError):
        pages_i = None
    if pages_i is None and total_i is not None:
        pages_i = max(1, math.ceil(total_i / REVIEW_PAGE_SIZE))
    return total_i, pages_i



# ---------------------------------------------------------------------------
# Review text cleaning (HTML, trailing «N из 10», title masking)
# ---------------------------------------------------------------------------

_HTML_TAG_RE = re.compile(r"<[^>]+>", re.IGNORECASE)
_BR_RE = re.compile(r"(?i)<br\s*/?>")
_P_CLOSE_RE = re.compile(r"(?i)</p>")
# Trailing score: "8 из 10", "8,5/10", "оценка: 10 из 10", "10 из 10 баллов".
_SCORE_CORE = r"(?P<score>\d{1,2}(?:[.,]\d+)?)\s*(?:из|/)\s*10(?:\s*баллов?)?"
# Trailing score may follow wording such as «Фильму заслуженные 10 из 10».
# We strip only the score token (and an optional «оценка:» right before it).
_TRAILING_SCORE_RE = re.compile(
    rf"(?:оценка\s*[:\-–]?\s*)?{_SCORE_CORE}\s*[.,!…]?\s*$",
    re.IGNORECASE,
)
_ANY_SCORE_RE = re.compile(_SCORE_CORE, re.IGNORECASE)
_MULTI_NL_RE = re.compile(r"\n{3,}")


def parse_author_score(raw: str) -> Optional[float]:
    s = raw.strip().replace(",", ".")
    try:
        value = float(s)
    except ValueError:
        return None
    if value < 0 or value > 10:
        return None
    if value == int(value):
        return float(int(value))
    return value


def strip_review_html(text: str) -> str:
    if not text:
        return ""
    out = html.unescape(text)
    out = _BR_RE.sub("\n", out)
    out = _P_CLOSE_RE.sub("\n", out)
    out = _HTML_TAG_RE.sub("", out)
    out = html.unescape(out)
    out = out.replace("\xa0", " ").replace("\r\n", "\n").replace("\r", "\n")
    out = _MULTI_NL_RE.sub("\n\n", out)
    return out.strip()


def extract_author_score(text: str) -> tuple[str, Optional[float], Optional[str]]:
    """Strip a trailing «N из 10» / «N/10» and return (text, score, source).

    A score is taken only from the end of the text. A match in the middle
    («3 из 10 ушли», «4/10 места», «5/10/2019») is not a rating.
    source is "trailing" or None.
    """
    if not text:
        return "", None, None
    score: Optional[float] = None
    cleaned = text
    for _ in range(8):
        match = _TRAILING_SCORE_RE.search(cleaned)
        if not match:
            break
        if score is None:
            score = parse_author_score(match.group("score"))
        cleaned = cleaned[: match.start()].rstrip(" \t\r\n.,;:—–-")
    cleaned = cleaned.strip()
    if score is None:
        return cleaned, None, None
    return cleaned, score, "trailing"


def clean_review_text(text: Optional[str]) -> tuple[str, Optional[float], Optional[str]]:
    raw = "" if text is None or (isinstance(text, float) and pd.isna(text)) else str(text)
    stripped = strip_review_html(raw)
    return extract_author_score(stripped)


def _title_aliases_from_values(*values: Any) -> list[str]:
    aliases: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value is None or (isinstance(value, float) and pd.isna(value)):
            continue
        text = str(value).strip()
        if not text:
            continue
        variants = {text, text.replace("ё", "е"), text.replace("Ё", "Е")}
        cleaned = clean_kion_title(text).cleaned_query
        if cleaned:
            variants.add(cleaned)
            variants.add(cleaned.replace("ё", "е"))
        for item in variants:
            key = item.casefold()
            if key and key not in seen:
                seen.add(key)
                aliases.append(item)
    aliases.sort(key=len, reverse=True)
    return aliases


def film_title_aliases(match: dict) -> list[str]:
    return _title_aliases_from_values(
        match.get("kp_name_ru"),
        match.get("kp_name_original"),
        match.get("cleaned_query"),
        match.get("cleaned_original"),
        match.get("title"),
        match.get("original_title"),
    )


def mask_film_titles(text: str, aliases: list[str], token: str = "[FILM]") -> str:
    """Replace film title mentions with [FILM], longest aliases first."""
    if not text or not aliases:
        return text
    out = text
    for alias in aliases:
        alias = alias.strip()
        if len(alias) < 2:
            continue
        escaped = re.escape(alias)
        if len(alias) <= 3:
            pattern = re.compile(rf"(?<![\w]){escaped}(?![\w])", re.IGNORECASE)
        else:
            pattern = re.compile(escaped, re.IGNORECASE)
        out = pattern.sub(token, out)
    return out


def titles_by_canonical(matches: list[dict], cmap: dict[int, int]) -> dict[int, list[str]]:
    """Union of title aliases for every kion item that shares a canonical kp_id."""
    buckets: dict[int, list[Any]] = defaultdict(list)
    for match in matches:
        item = match.get("item_id")
        kp = match.get("kp_id")
        try:
            item_i = int(item) if item is not None and not (isinstance(item, float) and pd.isna(item)) else None
        except (TypeError, ValueError):
            item_i = None
        try:
            kp_i = int(kp) if kp is not None and not (isinstance(kp, float) and pd.isna(kp)) else None
        except (TypeError, ValueError):
            kp_i = None
        canon = cmap.get(item_i) if item_i is not None else None
        if canon is None:
            canon = kp_i
        if canon is None:
            continue
        buckets[int(canon)].extend(
            [
                match.get("kp_name_ru"),
                match.get("kp_name_original"),
                match.get("cleaned_query"),
                match.get("cleaned_original"),
                match.get("title"),
                match.get("original_title"),
            ]
        )
    return {cid: _title_aliases_from_values(*vals) for cid, vals in buckets.items()}


# ---------------------------------------------------------------------------
# canonical_kp_id: catalog twins (accessible, 4K, exact-title duplicates)
# ---------------------------------------------------------------------------

def normalize_title_key(value: Optional[str]) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = unicodedata.normalize("NFKC", str(value)).strip().casefold().replace("ё", "е")
    text = re.sub(r"[«»\"'“”„()\[\]]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _year_int(value: Any) -> Optional[int]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _item_int(value: Any) -> Optional[int]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def build_canonical_kp_map(
    work: Optional[pd.DataFrame],
    matches: list[dict],
) -> tuple[dict[int, int], list[dict], dict]:
    """Map every kion_item_id to one canonical_kp_id when a unique match exists
    for the item itself or for a catalog twin (same cleaned title+year).

    Returns (item_id -> canonical_kp_id, row records, report).
    """
    rows: list[dict] = []
    if work is not None and len(work):
        for rec in work.to_dict(orient="records"):
            title = rec.get("title")
            original = rec.get("original_title")
            cleaned = clean_kion_title(title)
            cleaned_orig = clean_kion_title(original)
            item_id = _item_int(rec.get("item_id"))
            if item_id is None:
                continue
            rows.append(
                {
                    "row_no": _item_int(rec.get("row_no")),
                    "item_id": item_id,
                    "title": title,
                    "original_title": original,
                    "year": _year_int(rec.get("year")),
                    "cleaned_query": cleaned.cleaned_query,
                    "cleaned_original": cleaned_orig.cleaned_query,
                    "is_accessible_version": bool(
                        cleaned.is_accessible_version or cleaned_orig.is_accessible_version
                    ),
                    "cleanup_rules": list(cleaned.cleanup_rules) + [
                        r for r in cleaned_orig.cleanup_rules if r not in cleaned.cleanup_rules
                    ],
                    "kp_id": None,
                }
            )
    # Ensure every uniquely matched item is present even if worklist omitted it.
    by_item = {r["item_id"]: r for r in rows}
    unique_matches = [
        m
        for m in matches
        if m.get("unique") or is_unique_match(str(m.get("match_type") or ""))
    ]
    for match in unique_matches:
        item_id = _item_int(match.get("item_id"))
        kp_id = _item_int(match.get("kp_id"))
        if item_id is None or kp_id is None:
            continue
        if item_id not in by_item:
            cleaned = clean_kion_title(match.get("title"))
            cleaned_orig = clean_kion_title(match.get("original_title"))
            rec = {
                "row_no": _item_int(match.get("row_no")),
                "item_id": item_id,
                "title": match.get("title"),
                "original_title": match.get("original_title"),
                "year": _year_int(match.get("year") or match.get("kp_year")),
                "cleaned_query": match.get("cleaned_query") or cleaned.cleaned_query,
                "cleaned_original": match.get("cleaned_original") or cleaned_orig.cleaned_query,
                "is_accessible_version": bool(match.get("is_accessible_version")),
                "cleanup_rules": match.get("cleanup_rules") or [],
                "kp_id": kp_id,
            }
            rows.append(rec)
            by_item[item_id] = rec
        else:
            by_item[item_id]["kp_id"] = kp_id

    n = len(rows)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        a, b = find(i), find(j)
        if a != b:
            parent[b] = a

    index_of = {rows[i]["item_id"]: i for i in range(n)}
    keys: dict[tuple, list[int]] = defaultdict(list)
    by_kp: dict[int, list[int]] = defaultdict(list)
    for i, rec in enumerate(rows):
        year = rec.get("year")
        nq = normalize_title_key(rec.get("cleaned_query"))
        no = normalize_title_key(rec.get("cleaned_original"))
        if year and nq:
            keys[("ru", nq, year)].append(i)
        if year and no and no != nq:
            keys[("orig", no, year)].append(i)
        if rec.get("kp_id") is not None:
            by_kp[int(rec["kp_id"])].append(i)
    for idxs in keys.values():
        for j in idxs[1:]:
            union(idxs[0], j)
    for idxs in by_kp.values():
        for j in idxs[1:]:
            union(idxs[0], j)

    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)

    cmap: dict[int, int] = {}
    conflicts: list[dict] = []
    group_records: list[dict] = []
    n_duplicate_groups = 0
    for members in groups.values():
        members = sorted(members, key=lambda i: rows[i]["item_id"])
        kp_ids = sorted({int(rows[i]["kp_id"]) for i in members if rows[i].get("kp_id") is not None})
        group_id = f"g{rows[members[0]]['item_id']}"
        canonical = kp_ids[0] if len(kp_ids) == 1 else None
        source = None
        if len(kp_ids) > 1:
            conflicts.append(
                {
                    "group_id": group_id,
                    "item_ids": [rows[i]["item_id"] for i in members],
                    "kp_ids": kp_ids,
                }
            )
        elif len(kp_ids) == 1:
            source = "unique_match_or_inherited_twin"
            for i in members:
                item_id = rows[i]["item_id"]
                cmap[item_id] = canonical
                if rows[i].get("kp_id") == canonical:
                    rows[i]["canonical_source"] = "unique_match"
                else:
                    rows[i]["canonical_source"] = "inherited_twin"
        if len(members) > 1:
            n_duplicate_groups += 1
        for i in members:
            rec = rows[i]
            rec["canonical_kp_id"] = (
                canonical if canonical is not None else rec.get("kp_id")
            )
            rec["group_id"] = group_id
            rec["group_size"] = len(members)
            rec["is_duplicate_group"] = len(members) > 1
            if "canonical_source" not in rec:
                rec["canonical_source"] = "unmatched" if rec.get("kp_id") is None else "unique_match"
            group_records.append(rec)

    group_records.sort(key=lambda r: (r.get("row_no") is None, r.get("row_no") or 0, r["item_id"]))
    report = {
        "n_items": n,
        "n_with_canonical_kp_id": len(cmap),
        "n_duplicate_groups": n_duplicate_groups,
        "n_items_in_duplicate_groups": sum(1 for r in group_records if r["is_duplicate_group"]),
        "n_conflicts": len(conflicts),
        "conflicts": conflicts,
    }
    return cmap, group_records, report


def slice_duplicate_report(group_records: list[dict], start: int, end: int) -> dict:
    """Duplicate-group counts for worklist rows in [start, end]."""
    in_slice = [r for r in group_records if r.get("row_no") is not None and start <= int(r["row_no"]) <= end]
    later = [r for r in group_records if r.get("row_no") is not None and int(r["row_no"]) > end]
    later_groups = {r["group_id"] for r in later}
    groups: dict[str, list[dict]] = defaultdict(list)
    for rec in in_slice:
        groups[rec["group_id"]].append(rec)
    within = []
    with_later = []
    for gid, members in groups.items():
        if not members[0]["is_duplicate_group"]:
            continue
        if len(members) >= 2:
            within.append(gid)
        elif gid in later_groups:
            with_later.append(gid)
    return {
        "start": start,
        "end": end,
        "n_items": len(in_slice),
        "n_duplicate_groups_within_slice": len(within),
        "n_slice_items_with_twins_later": len(with_later),
        "duplicate_group_ids_within_slice": sorted(within),
        "group_ids_with_twins_later": sorted(with_later),
    }


def assert_no_canonical_item_leak(
    reviews: list[dict],
    pairs: Optional[list[dict]] = None,
    group_records: Optional[list[dict]] = None,
) -> dict:
    """Item-level leak checks on canonical_kp_id.

    The same film may have reviews in train, val and test (time split of
    *reviews*). What is forbidden is treating catalog twins as two films in
    pairs, caps or item identity, or writing two canonical ids for one item.
    """
    issues: list[str] = []
    item_to_canon: dict[int, int] = {}
    for rec in reviews:
        item_id = _item_int(rec.get("kion_item_id"))
        canon = _item_int(rec.get("canonical_kp_id") or rec.get("kp_id"))
        if item_id is None or canon is None:
            continue
        prev = item_to_canon.get(item_id)
        if prev is not None and prev != canon:
            issues.append(f"kion_item_id {item_id} maps to both {prev} and {canon}")
        item_to_canon[item_id] = canon
    if group_records:
        for rec in group_records:
            item_id = rec["item_id"]
            canon = rec.get("canonical_kp_id")
            if item_id in item_to_canon and canon is not None and int(canon) != item_to_canon[item_id]:
                issues.append(
                    f"canonical map / reviews disagree for item {item_id}: "
                    f"{canon} vs {item_to_canon[item_id]}"
                )
    if pairs:
        for pair in pairs:
            if pair.get("split") != "train":
                issues.append(f"pair split is {pair.get('split')!r}, expected train")
            a = _item_int(pair.get("canonical_kp_id_a") or pair.get("kp_id_a"))
            b = _item_int(pair.get("canonical_kp_id_b") or pair.get("kp_id_b"))
            if a is not None and a == b:
                issues.append(f"pair links a film to itself via canonical_kp_id={a}")
            if not pair.get("author_hash"):
                issues.append("pair is missing author_hash")
    if issues:
        raise AssertionError("canonical_kp_id leak: " + "; ".join(issues[:10]))
    return {"ok": True, "n_items_checked": len(item_to_canon), "n_pairs_checked": 0 if not pairs else len(pairs)}


def date_distribution(reviews: list[dict]) -> dict:
    out: dict[str, dict] = {}
    for split in ("train", "val", "test", "unknown"):
        rows = [r for r in reviews if r.get("split") == split]
        dates = [parse_review_date(r.get("date")) for r in rows]
        dates = [d for d in dates if d is not None]
        years = Counter(d.year for d in dates)
        n_2010_2014 = sum(1 for d in dates if 2010 <= d.year <= 2014)
        out[split] = {
            "n": len(rows),
            "n_with_date": len(dates),
            "min": min(dates).isoformat() if dates else None,
            "max": max(dates).isoformat() if dates else None,
            "year_counts": {str(y): years[y] for y in sorted(years)},
            "share_2010_2014": (n_2010_2014 / len(dates)) if dates else 0.0,
        }
    pre = sum(out[s]["n"] for s in ("train", "val"))
    out["val_share_of_precutoff"] = (out["val"]["n"] / pre) if pre else 0.0
    return out


def annotate_reviews_for_build(
    reviews: list[dict],
    matches: list[dict],
    work: Optional[pd.DataFrame],
    salt: Optional[bytes] = None,
    cmap: Optional[dict] = None,
    group_records: Optional[list[dict]] = None,
    creport: Optional[dict] = None,
    aliases: Optional[dict] = None,
    accumulate_report: bool = False,
) -> tuple[list[dict], list[dict], dict]:
    if cmap is None:
        cmap, group_records, creport = build_canonical_kp_map(work, matches)
    else:
        group_records = group_records or []
        creport = creport if creport is not None else {}
    if aliases is None:
        aliases = titles_by_canonical(matches, cmap)
    placeholders = placeholder_author_hashes(salt) if salt else set()
    out: list[dict] = []
    n_anonymous = 0
    n_score = 0
    n_html = 0
    for rec in reviews:
        row = dict(rec)
        item_id = _item_int(row.get("kion_item_id"))
        kp_id = _item_int(row.get("kp_id"))
        canon = cmap.get(item_id) if item_id is not None else None
        if canon is None:
            canon = kp_id
        row["canonical_kp_id"] = canon
        raw = row.get("text_raw")
        if raw is None or (isinstance(raw, float) and pd.isna(raw)):
            raw = row.get("text") or ""
        raw = "" if raw is None else str(raw)
        row["text_raw"] = raw
        if _HTML_TAG_RE.search(raw) or _BR_RE.search(raw):
            n_html += 1
        cleaned, score, score_source = clean_review_text(raw)
        row["text"] = cleaned
        row["author_score"] = score
        row["author_score_source"] = score_source
        row["text_len"] = len(cleaned)
        if score is not None:
            n_score += 1
        row["text_masked"] = mask_film_titles(cleaned, aliases.get(canon, []))
        row["split"] = split_of_date(parse_review_date(row.get("date")))
        is_anon = bool(row.get("author_is_anonymous")) or (
            row.get("author_hash") in placeholders if row.get("author_hash") else False
        )
        # Fresh parses already dropped the hash; also catch stored placeholders.
        if not row.get("author_hash"):
            # empty hash: only mark anonymous when we know it is a placeholder
            if is_anon:
                n_anonymous += 1
                row["author_hash"] = None
                row["author_is_anonymous"] = True
            else:
                row["author_is_anonymous"] = bool(row.get("author_is_anonymous"))
        elif is_anon:
            row["author_hash"] = None
            row["author_is_anonymous"] = True
            n_anonymous += 1
        else:
            row["author_is_anonymous"] = False
        out.append(row)
    if accumulate_report:
        creport["n_reviews_anonymous"] = int(creport.get("n_reviews_anonymous") or 0) + n_anonymous
        creport["n_reviews_with_author_score"] = int(creport.get("n_reviews_with_author_score") or 0) + n_score
        creport["n_reviews_with_html_tags"] = int(creport.get("n_reviews_with_html_tags") or 0) + n_html
    else:
        creport["n_reviews_anonymous"] = n_anonymous
        creport["n_reviews_with_author_score"] = n_score
        creport["n_reviews_with_html_tags"] = n_html
    return out, group_records, creport


def parse_review_row(item: dict, kp_id: int, kion_item_id: int, salt: bytes) -> dict:
    review_id = item.get("kinopoiskId") or item.get("reviewId")
    try:
        review_id = int(review_id) if review_id is not None else None
    except (TypeError, ValueError):
        review_id = None
    author = item.get("author") or item.get("reviewAutor") or item.get("reviewAuthor")
    text = item.get("description") or item.get("reviewDescription") or item.get("content") or item.get("text")
    title = item.get("title") if item.get("title") is not None else item.get("reviewTitle")
    sentiment = item.get("type") or item.get("reviewType") or item.get("sentiment")
    if isinstance(sentiment, str):
        sentiment = sentiment.strip().upper() or None
    raw_date = item.get("date") or item.get("reviewData") or item.get("createdAt")
    d = parse_review_date(raw_date)
    pos = item.get("positiveRating") if item.get("positiveRating") is not None else item.get("positive_rating")
    neg = item.get("negativeRating") if item.get("negativeRating") is not None else item.get("negative_rating")
    raw_text = text if isinstance(text, str) else ("" if text is None else str(text))
    cleaned, author_score, score_source = clean_review_text(raw_text)
    anonymous = is_placeholder_author(author)
    return {
        "review_id": review_id,
        "kp_id": int(kp_id),
        "kion_item_id": int(kion_item_id),
        "canonical_kp_id": int(kp_id),
        "sentiment": sentiment,
        "date": None if d is None else d.isoformat(),
        "author_hash": hash_author_name(salt, author),
        "author_is_anonymous": anonymous,
        "author_score": author_score,
        "author_score_source": score_source,
        "title": title,
        "text_raw": raw_text,
        "text": cleaned,
        "text_len": len(cleaned),
        "positive_rating": pos,
        "negative_rating": neg,
        "film_rating": None,
        "split": split_of_date(d),
    }


def _tertile_edges(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    s = sorted(values)
    n = len(s)

    def at(q: float) -> float:
        if n == 1:
            return float(s[0])
        i = min(n - 1, max(0, int(round(q * (n - 1)))))
        return float(s[i])

    return at(1 / 3), at(2 / 3)


def sample_positive_texts(
    reviews: list[dict],
    min_n: int = TEXTS_MIN,
    max_n: int = TEXTS_MAX,
    min_chars: int = MIN_TEXT_CHARS,
) -> list[dict]:
    """Up to max_n informative positive reviews, stratified by length and date.

    The caller passes one split. TEXTS_MAX is not applied once per split and
    then concatenated: that put val and test texts into the vector file.
    """
    if max_n < min_n:
        max_n = min_n

    pos = [r for r in reviews if (r.get("sentiment") or "").upper() == "POSITIVE"]
    informative = [r for r in pos if int(r.get("text_len") or 0) >= min_chars and r.get("text")]
    if len(informative) <= max_n:
        return sorted(
            informative,
            key=lambda r: (r.get("date") or "", r.get("review_id") or 0, r.get("kp_id") or 0),
        )
    lengths = [int(r["text_len"]) for r in informative]
    dated = []
    for r in informative:
        d = parse_review_date(r.get("date"))
        if d is not None:
            dated.append((d.toordinal(), r))
    l1, l2 = _tertile_edges(lengths)
    ords = [o for o, _ in dated]
    d1, d2 = _tertile_edges(ords) if ords else (0.0, 0.0)

    def length_bin(n: int) -> int:
        if n <= l1:
            return 0
        if n <= l2:
            return 1
        return 2

    def date_bin(r: dict) -> int:
        d = parse_review_date(r.get("date"))
        if d is None:
            return 3
        o = d.toordinal()
        if o <= d1:
            return 0
        if o <= d2:
            return 1
        return 2

    cells: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for r in informative:
        cells[(length_bin(int(r["text_len"])), date_bin(r))].append(r)
    for key in list(cells):
        cells[key] = sorted(
            cells[key],
            key=lambda r: (r.get("date") or "", r.get("review_id") or 0, r.get("kp_id") or 0),
        )
    occupied = sorted(cells, key=lambda k: (-len(cells[k]), k))
    n_cells = len(occupied)
    base = max_n // n_cells
    rem = max_n % n_cells
    quota = {k: base + (1 if i < rem else 0) for i, k in enumerate(occupied)}
    picked: list[dict] = []
    leftover_slots = 0
    leftovers: list[dict] = []
    for k in occupied:
        take = min(quota[k], len(cells[k]))
        picked.extend(cells[k][:take])
        leftovers.extend(cells[k][take:])
        leftover_slots += max(0, quota[k] - take)
    if leftover_slots and leftovers:
        leftovers = sorted(
            leftovers,
            key=lambda r: (r.get("date") or "", r.get("review_id") or 0, r.get("kp_id") or 0),
        )
        picked.extend(leftovers[:leftover_slots])
    picked = sorted(
        picked,
        key=lambda r: (r.get("date") or "", r.get("review_id") or 0, r.get("kp_id") or 0),
    )
    return picked[:max_n]


def texts_for_vectors(
    reviews: list[dict],
    min_n: int = TEXTS_MIN,
    max_n: int = TEXTS_MAX,
    min_chars: int = MIN_TEXT_CHARS,
    split: str = "train",
) -> list[dict]:
    """Sample written into texts_sample. Only the train split, one cap."""
    subset = [r for r in reviews if (r.get("split") or "unknown") == split]
    return sample_positive_texts(subset, min_n=min_n, max_n=max_n, min_chars=min_chars)


def refresh_splits(frame: pd.DataFrame) -> pd.DataFrame:
    """Split is a function of date and split_config, not a frozen label."""
    if not len(frame) or "date" not in frame.columns:
        return frame
    out = frame.copy()
    out["split"] = [split_of_date(parse_review_date(value)) for value in out["date"].tolist()]
    return out


def sample_texts_by_film(
    by_film: dict[int, list[dict]],
    *,
    min_n: int = TEXTS_MIN,
    max_n: int = TEXTS_MAX,
    min_chars: int = MIN_TEXT_CHARS,
) -> list[dict]:
    """Same sample build and publish write. Train only, one cap per film."""
    sampled: list[dict] = []
    for film_id, rows in sorted(by_film.items()):
        for rec in texts_for_vectors(rows, min_n=min_n, max_n=max_n, min_chars=min_chars):
            copied = dict(rec)
            copied.pop("author", None)
            copied.pop("author_name", None)
            copied["sample_kp_id"] = int(film_id)
            copied["canonical_kp_id"] = int(film_id)
            sampled.append(copied)
    return sampled


def clear_placeholder_hash(row: dict, placeholders: set[str]) -> bool:
    """Clear a stored service-nick hash. Returns True when the row changed."""
    stored = row.get("author_hash")
    if not author_hash_present(stored) or stored not in placeholders:
        return False
    row["author_hash"] = None
    row["author_is_anonymous"] = True
    return True


def build_author_pairs(reviews: list[dict], cap: int = PAIR_CAP, seed: int = PAIR_SEED) -> list[dict]:
    """Pairs of canonical films the same author_hash reviewed positively in *train*.

    Val and test are excluded. Placeholder / anonymous authors (empty hash)
    are excluded. Catalog twins share canonical_kp_id and count as one film.
    Candidates are shuffled with a fixed seed before the per-author and
    per-film caps, so the lowest film ids are not the hubs.
    """
    by_author: dict[str, dict[int, dict]] = defaultdict(dict)
    for r in reviews:
        if r.get("split") != "train":
            continue
        if (r.get("sentiment") or "").upper() != "POSITIVE":
            continue
        if r.get("author_is_anonymous") or not author_hash_present(r.get("author_hash")):
            continue
        h = r.get("author_hash")
        kp = r.get("canonical_kp_id") if r.get("canonical_kp_id") is not None else r.get("kp_id")
        if not h or kp is None:
            continue
        kp = int(kp)
        prev = by_author[h].get(kp)
        if prev is None or (r.get("date") or "9999") < (prev.get("date") or "9999"):
            by_author[h][kp] = r

    candidates: list[dict] = []
    for h in sorted(by_author):
        films = sorted(by_author[h], key=lambda i: int(i))
        if len(films) < 2:
            continue
        for i, a in enumerate(films):
            for b in films[i + 1 :]:
                if int(a) == int(b):
                    continue
                ra, rb = by_author[h][a], by_author[h][b]
                candidates.append(
                    {
                        "author_hash": h,
                        "kp_id_a": int(a),
                        "kp_id_b": int(b),
                        "canonical_kp_id_a": int(a),
                        "canonical_kp_id_b": int(b),
                        "kion_item_id_a": ra.get("kion_item_id"),
                        "kion_item_id_b": rb.get("kion_item_id"),
                        "date_a": ra.get("date"),
                        "date_b": rb.get("date"),
                        "split": "train",
                    }
                )
    rng = random.Random(seed)
    rng.shuffle(candidates)
    pairs: list[dict] = []
    film_count: Counter = Counter()
    author_count: Counter = Counter()
    for pair in candidates:
        h = pair["author_hash"]
        a = pair["kp_id_a"]
        b = pair["kp_id_b"]
        if author_count[h] >= cap or film_count[a] >= cap or film_count[b] >= cap:
            continue
        pairs.append(pair)
        author_count[h] += 1
        film_count[a] += 1
        film_count[b] += 1
    pairs.sort(key=lambda p: (p["author_hash"], p["kp_id_a"], p["kp_id_b"]))
    return pairs


def _percentile(sorted_vals: list[int], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    i = min(len(sorted_vals) - 1, max(0, int(round(q * (len(sorted_vals) - 1)))))
    return float(sorted_vals[i])


def author_score_present(value: Any) -> bool:
    """True only for a parsed score. None and NaN are missing, not a rating."""
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        return False
    return True


def author_diagnostics(reviews: list[dict]) -> dict:
    hashes = [r.get("author_hash") for r in reviews]
    n_missing = sum(1 for h in hashes if not author_hash_present(h))
    present = [h for h in hashes if author_hash_present(h)]
    by_h = Counter(present)
    pos_train = [
        r
        for r in reviews
        if r.get("split") == "train" and (r.get("sentiment") or "").upper() == "POSITIVE" and author_hash_present(r.get("author_hash"))
    ]
    films_per_author = defaultdict(set)
    n_anonymous = sum(1 for r in reviews if r.get("author_is_anonymous"))
    for r in pos_train:
        film = r.get("canonical_kp_id") if r.get("canonical_kp_id") is not None else r.get("kp_id")
        films_per_author[r["author_hash"]].add(film)
    n_pair_eligible = sum(1 for s in films_per_author.values() if len(s) >= 2)
    return {
        "n_reviews": len(reviews),
        "n_with_author_hash": len(present),
        "n_missing_author": n_missing,
        "n_anonymous_placeholder": n_anonymous,
        "n_unique_author_hash": len(by_h),
        "reviews_per_author_p50": _percentile(sorted(by_h.values()), 0.5) if by_h else 0,
        "reviews_per_author_p90": _percentile(sorted(by_h.values()), 0.9) if by_h else 0,
        "reviews_per_author_max": max(by_h.values()) if by_h else 0,
        "n_authors_with_2plus_reviews": sum(1 for v in by_h.values() if v >= 2),
        "n_authors_pair_eligible_pos_train": n_pair_eligible,
        "note": (
            "author_hash = HMAC-SHA256(salt, stripped display name), no id:/name: prefix. "
            "kp_client.hash_author and pk_client.hash_author prefix the key (id: or name:) "
            "and must not be joined to this column. The unofficial API has no authorId. "
            "A 288-review PoiskKino note is not a collision check: no local dump with "
            "authorId is large enough to remeasure name/id collisions. A later nick change "
            "splits one person into two hashes (fewer pairs, no false pairs). Two people "
            "sharing a login would collide; that cannot be ruled out from names alone. "
            "Service nick «Кинопоиск» (and case variants) is treated as anonymous: "
            "the review is kept, author_hash is empty, and it does not enter pairs."
        ),
    }


def author_signal_report(reviews: list[dict]) -> dict:
    """G1 signal: author_score coverage and the nickname-collision proxy.

    Empty hashes, including the service nick, are not authors. NaN scores
    are not coverage. Does not re-hash names.
    """
    diag = author_diagnostics(reviews)
    n = len(reviews)
    n_score = sum(1 for r in reviews if author_score_present(r.get("author_score")))
    n_train = sum(1 for r in reviews if r.get("split") == "train")
    n_score_train = sum(
        1
        for r in reviews
        if r.get("split") == "train" and author_score_present(r.get("author_score"))
    )
    diag["n_with_author_score"] = n_score
    diag["author_score_share"] = (n_score / n) if n else 0.0
    diag["n_with_author_score_train"] = n_score_train
    diag["author_score_share_train"] = (n_score_train / n_train) if n_train else 0.0
    return diag


def effective_size_audit(reviews: list[dict], matches: list[dict], n_catalog: int, pairs: list[dict]) -> dict:
    by_film: dict[int, list[dict]] = defaultdict(list)
    for r in reviews:
        film = r.get("canonical_kp_id") if r.get("canonical_kp_id") is not None else r.get("kp_id")
        by_film[int(film)].append(r)

    def n_with(min_n: int) -> int:
        return sum(1 for rows in by_film.values() if len(rows) >= min_n)

    def n_pos_info(min_n: int, min_chars: int = MIN_TEXT_CHARS, split: Optional[str] = None) -> int:
        return sum(
            1
            for rows in by_film.values()
            if sum(
                1
                for r in rows
                if (split is None or r.get("split") == split)
                and (r.get("sentiment") or "").upper() == "POSITIVE"
                and int(r.get("text_len") or 0) >= min_chars
            )
            >= min_n
        )

    unique_matches = [m for m in matches if m.get("unique") or is_unique_match(str(m.get("match_type") or ""))]
    films_in_pairs = set()
    for p in pairs:
        films_in_pairs.add(int(p.get("canonical_kp_id_a") or p["kp_id_a"]))
        films_in_pairs.add(int(p.get("canonical_kp_id_b") or p["kp_id_b"]))
    n_test = sum(1 for r in reviews if r.get("split") == "test")
    n_val = sum(1 for r in reviews if r.get("split") == "val")
    n_train = sum(1 for r in reviews if r.get("split") == "train")
    return {
        "n_catalog": n_catalog,
        "n_unique_matches": len(unique_matches),
        "match_rate": (len(unique_matches) / n_catalog) if n_catalog else 0.0,
        "n_films_with_reviews": len(by_film),
        "films_with_ge_1_reviews": n_with(1),
        "films_with_ge_5_reviews": n_with(5),
        "films_with_ge_10_reviews": n_with(10),
        "films_with_ge_30_reviews": n_with(30),
        "films_with_ge_50_reviews": n_with(50),
        "films_with_ge_1_informative_positive": n_pos_info(1, split="train"),
        "films_with_ge_5_informative_positive": n_pos_info(5, split="train"),
        "films_with_ge_10_informative_positive": n_pos_info(10, split="train"),
        "films_with_ge_30_informative_positive": n_pos_info(30, split="train"),
        "films_with_ge_1_informative_positive_all_splits": n_pos_info(1),
        "g1_split": "train",
        "n_reviews_with_author_score": sum(1 for r in reviews if author_score_present(r.get("author_score"))),
        "n_reviews_with_author_score_train": sum(
            1 for r in reviews if r.get("split") == "train" and author_score_present(r.get("author_score"))
        ),
        "n_reviews": len(reviews),
        "n_reviews_train": n_train,
        "n_reviews_val": n_val,
        "n_reviews_test": n_test,
        "n_pairs": len(pairs),
        "n_films_in_pairs": len(films_in_pairs),
        "val_start_inclusive": VAL_START.isoformat(),
        "train_end_inclusive": TRAIN_END.isoformat(),
        "val_boundary_note": VAL_BOUNDARY_NOTE,
        "date_distribution": date_distribution(reviews),
        "kion_coviews": {
            "built": False,
            "policy": (
                "Kion co-views, if built, may use only the new train "
                "(before VAL_START). Val and test are excluded, same as author_pairs."
            ),
        },
    }


@dataclass
class Paths:
    out: Path

    @property
    def api_log(self) -> Path:
        return self.out / "api_log.jsonl"

    @property
    def match_dir(self) -> Path:
        return self.out / "match"

    def match_row(self, row_no: int) -> Path:
        return self.match_dir / "rows" / f"{int(row_no):05d}.json"

    @property
    def match_progress(self) -> Path:
        return self.match_dir / "progress.json"

    @property
    def match_table(self) -> Path:
        return self.out / "matches.parquet"

    @property
    def reviews_dir(self) -> Path:
        return self.out / "reviews"

    def review_film(self, kp_id: int) -> Path:
        return self.reviews_dir / "films" / f"{int(kp_id)}.json"

    def review_progress(self) -> Path:
        return self.reviews_dir / "progress.json"

    def review_page_state(self, kp_id: int) -> Path:
        return self.reviews_dir / "state" / f"{int(kp_id)}.json"


def load_progress(path: Path) -> dict:
    if not path.is_file():
        return {"completed_row_nos": [], "updated_at_msk": None}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"completed_row_nos": [], "updated_at_msk": None}


def completed_from_progress(path: Path) -> set[int]:
    data = load_progress(path)
    return {int(x) for x in data.get("completed_row_nos") or []}


def write_progress(path: Path, completed: set[int], extra: Optional[dict] = None) -> None:
    first_gap = None
    if completed:
        n = max(completed)
        for i in range(1, n + 2):
            if i not in completed:
                first_gap = i
                break
    doc = {
        "completed_row_nos": sorted(completed),
        "n_completed": len(completed),
        "next_unprocessed_row_no": first_gap,
        "updated_at_msk": msk_now_iso(),
    }
    if extra:
        doc.update(extra)
    atomic_write_json(path, doc)


class OfflineUncached(RuntimeError):
    """A request would have hit the network while --offline is set."""


def request_estimate(n_items: int, already_matched: int = 0, already_reviewed: int = 0) -> dict:
    """Planning estimate (not a measurement)."""
    remaining_match = max(0, n_items - already_matched)
    match_req = int(round(remaining_match * PLAN_MATCH_PER_ITEM))
    expected_matches = int(round(n_items * PLAN_MATCH_RATE))
    remaining_review_films = max(0, expected_matches - already_reviewed)
    review_req = int(round(remaining_review_films * PLAN_REVIEW_PAGES))
    return {
        "n_items": n_items,
        "already_matched": already_matched,
        "already_reviewed": already_reviewed,
        "match_requests_typical": match_req,
        "review_requests_typical": review_req,
        "total_requests_typical": match_req + review_req,
        "match_requests_range": [remaining_match, remaining_match * SEARCH_PAGE_CAP * 2],
        "assumptions": {
            "match_requests_per_item": PLAN_MATCH_PER_ITEM,
            "unique_match_rate": PLAN_MATCH_RATE,
            "review_pages_per_matched_film": PLAN_REVIEW_PAGES,
            "search_page_cap": SEARCH_PAGE_CAP,
            "review_page_size": REVIEW_PAGE_SIZE,
        },
        "full_catalog_planning": {
            "n": 15_706,
            "match_requests": PLAN_FULL_MATCH_REQ,
            "review_requests": PLAN_FULL_REVIEW_REQ,
            "total_requests": PLAN_FULL_TOTAL,
            "source": "notes/api_probe_report.md",
        },
        "note": "Estimates only. Already-cached rows cost 0 new requests. "
        "Do not treat this as measured coverage.",
    }


def format_estimate(est: dict, title: str) -> str:
    lines = [
        f"=== request estimate: {title} ===",
        f"  items in this scope: {est['n_items']}",
        f"  already matched / reviews-done: {est['already_matched']} / {est['already_reviewed']}",
        f"  match requests (typical): {est['match_requests_typical']}  "
        f"(range {est['match_requests_range'][0]}-{est['match_requests_range'][1]})",
        f"  review requests (typical): {est['review_requests_typical']}",
        f"  total (typical): {est['total_requests_typical']}",
        f"  full catalog planning (15,706 items): "
        f"{PLAN_FULL_MATCH_REQ} match + {PLAN_FULL_REVIEW_REQ} reviews = {PLAN_FULL_TOTAL} requests",
        f"  at 5 req/s plus latency, a 100-row batch is minutes; the full catalog is "
        f"on the order of a day of wall time. Live unofficial quota (500 vs 1,000,000) is learned from 402/headers; no local cap.",
        f"  {est['note']}",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Collector
# ---------------------------------------------------------------------------


@dataclass
class CollectConfig:
    out: Path = DEFAULT_OUT
    worklist: Path = DEFAULT_WORKLIST
    key_path: Path = DEFAULT_KION_KEY
    interactions_path: Path = DEFAULT_KION_INTER
    klemin_dir: Path = DEFAULT_KLEMIN
    batch_size: int = DEFAULT_BATCH
    start: Optional[int] = None
    end: Optional[int] = None
    rate: float = DEFAULT_RATE
    year_tol: int = YEAR_TOL
    daily_budget: Optional[int] = DEFAULT_DAILY_BUDGET
    review_page_cap: Optional[int] = None
    offline: bool = False
    estimate_only: bool = False
    texts_min: int = TEXTS_MIN
    texts_max: int = TEXTS_MAX
    pair_cap: int = PAIR_CAP
    min_text_chars: int = MIN_TEXT_CHARS
    salt_path: Path = SALT_PATH
    root: Path = ROOT
    title_cleanup: bool = True
    rematch_cleaned: bool = False


def load_publish_holds(path: Optional[Path]) -> list[dict]:
    """Rows that must not enter the published tables. Not a replacement id."""
    if path is None or not Path(path).is_file():
        return []
    frame = pd.read_csv(path)
    holds: list[dict] = []
    for rec in frame.to_dict("records"):
        row_no = _item_int(rec.get("row_no"))
        rejected = _item_int(rec.get("rejected_kp_id"))
        if row_no is None or rejected is None:
            continue
        holds.append(
            {
                "row_no": row_no,
                "item_id": _item_int(rec.get("item_id")),
                "rejected_kp_id": rejected,
                "reason": _csv_text(rec.get("reason")),
                "reviewed_at_msk": _csv_text(rec.get("reviewed_at_msk")),
            }
        )
    return holds


def load_collector_holds(
    root: Optional[Path] = None,
    worklist: Optional[Path] = None,
    out: Optional[Path] = None,
) -> list[dict]:
    """First existing hold file. A side build dir with no file still sees the project file."""
    for path in manual_hold_paths(root, worklist, out):
        if path.is_file():
            return load_publish_holds(path)
    return []


def apply_publish_holds(matches: list[dict], holds: list[dict]) -> list[dict]:
    """A held row is not unique. The rejected kp_id is cleared, not replaced."""
    by_row = {int(h["row_no"]): h for h in holds}
    out: list[dict] = []
    for doc in matches:
        row_no = _item_int(doc.get("row_no"))
        hold = by_row.get(row_no) if row_no is not None else None
        if hold is None:
            out.append(doc)
            continue
        item = _item_int(doc.get("item_id"))
        if hold.get("item_id") is not None and item is not None and int(hold["item_id"]) != item:
            out.append(doc)
            continue
        copied = dict(doc)
        copied["unique"] = False
        copied["kp_id"] = None
        copied["match_type"] = "held"
        copied["source"] = "hold"
        copied["reason"] = hold.get("reason") or f"held; rejected kp_id {hold['rejected_kp_id']}"
        copied["rejected_kp_id"] = int(hold["rejected_kp_id"])
        out.append(copied)
    return out


def prepare_new_review(
    row: dict,
    cmap: dict,
    aliases: dict,
    placeholders: set[str],
) -> dict:
    """Canonical id and title mask for a review that is not yet published.

    Does not re-hash a stored author_hash. A placeholder hash is cleared.
    """
    row = dict(row)
    row.pop("author", None)
    row.pop("author_name", None)
    row.pop("_author_name", None)
    item_id = _item_int(row.get("kion_item_id"))
    kp_id = _item_int(row.get("kp_id"))
    canon = cmap.get(item_id) if item_id is not None else None
    if canon is None:
        canon = kp_id
    row["canonical_kp_id"] = canon
    stored = row.get("author_hash")
    is_anon = bool(row.get("author_is_anonymous")) or (bool(stored) and stored in placeholders)
    if is_anon:
        row["author_hash"] = None
        row["author_is_anonymous"] = True
    else:
        row["author_is_anonymous"] = False
    text = "" if row.get("text") is None else str(row.get("text"))
    row["text_masked"] = mask_film_titles(text, aliases.get(canon, []) if canon is not None else [])
    if not row.get("split"):
        row["split"] = split_of_date(parse_review_date(row.get("date")))
    return row


def splice_by_review_id(
    existing: pd.DataFrame,
    added: list[dict],
    columns: list[str],
) -> tuple[pd.DataFrame, int]:
    """Append review_ids that are not already in *existing*. Existing rows stay byte-stable."""
    have: set[int] = set()
    if len(existing) and "review_id" in existing.columns:
        have = {int(x) for x in existing["review_id"].dropna().tolist()}
    fresh: list[dict] = []
    for row in added:
        rid = _item_int(row.get("review_id"))
        if rid is None or rid in have:
            continue
        have.add(rid)
        fresh.append({col: row.get(col) for col in columns})
    if not fresh:
        return existing, 0
    extra = pd.DataFrame(fresh, columns=columns)
    return pd.concat([existing, extra], ignore_index=True), len(fresh)


def fill_empty_canonical(old: pd.DataFrame, new: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Keep every canonical id already published. Fill only empty cells."""
    if not len(old) or "item_id" not in old.columns or "canonical_kp_id" not in old.columns:
        return new, 0
    new_by: dict[int, dict] = {}
    for rec in new.to_dict("records"):
        item = _item_int(rec.get("item_id"))
        if item is not None:
            new_by[item] = rec
    out = old.copy()
    filled = 0
    fields = (
        "kp_id",
        "canonical_kp_id",
        "canonical_source",
        "group_id",
        "group_size",
        "is_duplicate_group",
    )
    for idx, rec in out.iterrows():
        if _item_int(rec.get("canonical_kp_id")) is not None:
            continue
        src = new_by.get(_item_int(rec.get("item_id")))
        if src is None or _item_int(src.get("canonical_kp_id")) is None:
            continue
        for col in fields:
            if col in out.columns and col in src:
                out.at[idx, col] = src[col]
        filled += 1
    return out, filled


def extend_text_sample(
    existing: pd.DataFrame,
    by_film: dict[int, list[dict]],
    *,
    min_n: int = TEXTS_MIN,
    max_n: int = TEXTS_MAX,
    min_chars: int = MIN_TEXT_CHARS,
) -> tuple[pd.DataFrame, int]:
    """Keep published sample rows. Add a row only when nothing already sampled is dropped."""
    old_ids: set[int] = set()
    by_old_film: dict[int, set[int]] = defaultdict(set)
    if len(existing) and "review_id" in existing.columns:
        for rec in existing.to_dict("records"):
            rid = _item_int(rec.get("review_id"))
            film = rec.get("sample_kp_id")
            if film is None or (isinstance(film, float) and pd.isna(film)):
                film = rec.get("canonical_kp_id")
            film_id = _item_int(film)
            if rid is None:
                continue
            old_ids.add(rid)
            if film_id is not None:
                by_old_film[film_id].add(rid)
    gained: list[dict] = []
    for film_id, rows in sorted(by_film.items()):
        taken = texts_for_vectors(rows, min_n=min_n, max_n=max_n, min_chars=min_chars)
        taken_ids = {rid for rid in (_item_int(r.get("review_id")) for r in taken) if rid is not None}
        previous = by_old_film.get(int(film_id), set())
        if previous and not previous.issubset(taken_ids):
            continue
        for rec in taken:
            rid = _item_int(rec.get("review_id"))
            if rid is None or rid in old_ids:
                continue
            copied = dict(rec)
            copied.pop("author", None)
            copied.pop("author_name", None)
            copied["sample_kp_id"] = int(film_id)
            copied["canonical_kp_id"] = int(film_id)
            gained.append(copied)
            old_ids.add(rid)
    if not gained:
        return existing, 0
    columns = list(existing.columns) if len(existing) else list(gained[0].keys())
    extra = pd.DataFrame([{col: rec.get(col) for col in columns} for rec in gained], columns=columns)
    return pd.concat([existing, extra], ignore_index=True), len(gained)


def extend_author_pairs(
    existing: list[dict],
    reviews: list[dict],
    new_ids: set[int],
    cap: int = PAIR_CAP,
) -> tuple[list[dict], int]:
    """Keep every published pair. Add one only when a new train-positive review creates it."""
    kept = [dict(pair) for pair in existing]
    author_count: Counter = Counter()
    film_count: Counter = Counter()
    seen: set[tuple] = set()
    for pair in kept:
        author = pair.get("author_hash")
        left = int(pair["kp_id_a"])
        right = int(pair["kp_id_b"])
        author_count[author] += 1
        film_count[left] += 1
        film_count[right] += 1
        seen.add((author, left, right))
    by_author: dict[str, dict[int, dict]] = defaultdict(dict)
    for rec in reviews:
        if rec.get("split") != "train":
            continue
        if (rec.get("sentiment") or "").upper() != "POSITIVE":
            continue
        if rec.get("author_is_anonymous") or not author_hash_present(rec.get("author_hash")):
            continue
        film = rec.get("canonical_kp_id") if rec.get("canonical_kp_id") is not None else rec.get("kp_id")
        film_id = _item_int(film)
        if film_id is None:
            continue
        prev = by_author[rec["author_hash"]].get(film_id)
        if prev is None or (rec.get("date") or "9999") < (prev.get("date") or "9999"):
            by_author[rec["author_hash"]][film_id] = rec
    candidates: list[dict] = []
    for author, films in by_author.items():
        ids = sorted(films)
        if len(ids) < 2:
            continue
        for i, left in enumerate(ids):
            for right in ids[i + 1 :]:
                if (author, left, right) in seen:
                    continue
                left_row, right_row = films[left], films[right]
                left_new = _item_int(left_row.get("review_id")) in new_ids
                right_new = _item_int(right_row.get("review_id")) in new_ids
                if not left_new and not right_new:
                    continue
                candidates.append(
                    {
                        "author_hash": author,
                        "kp_id_a": int(left),
                        "kp_id_b": int(right),
                        "canonical_kp_id_a": int(left),
                        "canonical_kp_id_b": int(right),
                        "kion_item_id_a": left_row.get("kion_item_id"),
                        "kion_item_id_b": right_row.get("kion_item_id"),
                        "date_a": left_row.get("date"),
                        "date_b": right_row.get("date"),
                        "split": "train",
                    }
                )
    candidates.sort(key=lambda pair: (pair["author_hash"], pair["kp_id_a"], pair["kp_id_b"]))
    added: list[dict] = []
    for pair in candidates:
        author = pair["author_hash"]
        left = pair["kp_id_a"]
        right = pair["kp_id_b"]
        if author_count[author] >= cap or film_count[left] >= cap or film_count[right] >= cap:
            continue
        added.append(pair)
        author_count[author] += 1
        film_count[left] += 1
        film_count[right] += 1
        seen.add((author, left, right))
    return kept + added, len(added)


class UnofficialCollector:
    def __init__(self, cfg: CollectConfig, client: Any = None, salt: Optional[bytes] = None):
        self.cfg = cfg
        self.paths = Paths(Path(cfg.out))
        self.paths.out.mkdir(parents=True, exist_ok=True)
        self._client = client
        self._salt = salt
        self._klemin: Optional[dict[int, dict]] = None
        self.stop = {"stop": False, "signum": None}
        self.stats = Counter()

    @property
    def salt(self) -> bytes:
        if self._salt is None:
            self._salt = load_salt(self.cfg.salt_path)
        return self._salt

    @property
    def klemin_map(self) -> dict[int, dict]:
        if self._klemin is None:
            self._klemin = load_klemin_kion_map(self.cfg.klemin_dir)
        return self._klemin

    def _overrides(self) -> dict[int, dict]:
        cached = getattr(self, "_manual_overrides", None)
        if cached is None:
            paths = manual_override_paths(self.cfg.root, self.cfg.worklist, self.cfg.out)
            cached = load_manual_kp_overrides(*paths)
            self._manual_overrides = cached
        return cached

    def _holds(self) -> list[dict]:
        cached = getattr(self, "_manual_holds", None)
        if cached is None:
            cached = load_collector_holds(self.cfg.root, self.cfg.worklist, self.cfg.out)
            self._manual_holds = cached
        return cached

    def _with_override(self, doc: dict) -> dict:
        return apply_manual_kp_override(doc, self._overrides())

    def processing_order(self, work: pd.DataFrame) -> list[int]:
        """Train-only Kion views, then a popularity-stratum round-robin.

        Watches on or after VAL_START are excluded so the holdout does not
        rank the catalog. Within the train counts, hot/mid/cold tertiles are
        interleaved so a batch is not only the most-watched titles.
        """
        counts = item_view_counts(self.cfg.interactions_path, before=VAL_START)
        return row_order_by_views(work, counts, stratify=True)

    def _canonical_map_by_item(self) -> dict[int, dict]:
        if getattr(self, "_cmap_by_item", None) is not None:
            return self._cmap_by_item
        self._cmap_by_item: dict[int, dict] = {}
        for name in ("canonical_kp_map.parquet", "canonical_kp_map.csv"):
            path = self.paths.out / name
            if not path.is_file():
                continue
            frame = pd.read_parquet(path) if name.endswith(".parquet") else pd.read_csv(path)
            for rec in frame.to_dict("records"):
                item = rec.get("item_id")
                if item is None or (isinstance(item, float) and pd.isna(item)):
                    continue
                self._cmap_by_item[int(item)] = rec
            break
        return self._cmap_by_item

    def _inherit_canonical_twin(self, row: dict, cleanup: dict) -> Optional[dict]:
        """0-request unique match: a 4K / accessible / title-year twin already has a kp_id."""
        rec = self._canonical_map_by_item().get(int(row["item_id"]))
        if not rec:
            return None
        kp = rec.get("canonical_kp_id")
        try:
            if kp is None or (isinstance(kp, float) and pd.isna(kp)):
                return None
            kp = int(kp)
        except (TypeError, ValueError):
            return None
        source = str(rec.get("canonical_source") or "")
        inherit = source in {"inherited_twin", "title_year_twin"} or bool(
            rec.get("is_accessible_version") or rec.get("is_duplicate_group")
        )
        if not inherit:
            return None
        return {
            "kp_id": kp,
            "name_ru": rec.get("canonical_title") or rec.get("title"),
            "name_original": rec.get("canonical_original_title") or rec.get("original_title"),
            "year": rec.get("year"),
            "type": rec.get("type") or rec.get("kp_type"),
        }

    def _probe_official_quota(self) -> None:
        """Ask the official quota endpoint at the start of a network collection run only."""
        if self.cfg.offline:
            return
        client = self.client()
        info = getattr(client, "get_api_key_info", None)
        if not callable(info):
            return
        info()

    def client(self) -> Any:
        if self._client is not None:
            return self._client
        if self.cfg.offline:
            raise OfflineUncached("offline mode: no API client is attached")
        from kp_client import KPClient  # local import: tests never need this

        self._client = KPClient(
            root=self.cfg.root,
            max_rps=self.cfg.rate,
            daily_budget=self.cfg.daily_budget,
            session_budget=None,
        )
        return self._client

    def log(self, record: dict) -> None:
        rec = dict(record)
        rec.setdefault("timestamp_msk", msk_now_iso())
        append_jsonl(self.paths.api_log, rec)

    def load_rows(self) -> pd.DataFrame:
        if not self.cfg.worklist.is_file():
            write_worklist(self.cfg.worklist, self.cfg.key_path, self.cfg.interactions_path)
        return load_worklist(self.cfg.worklist)

    def completed_match_rows(self) -> set[int]:
        done = set()
        row_dir = self.paths.match_dir / "rows"
        if row_dir.is_dir():
            for p in row_dir.glob("*.json"):
                try:
                    doc = json.loads(p.read_text(encoding="utf-8"))
                except (json.JSONDecodeError, OSError):
                    continue
                if doc.get("terminal"):
                    done.add(int(doc["row_no"]))
        done |= completed_from_progress(self.paths.match_progress)
        return done

    def _call_search(self, keyword: str, page: int) -> dict:
        self.stats["search_calls"] += 1
        try:
            resp = self.client().search_by_keyword(keyword, page=page)
        except OfflineUncached:
            self.stats["search_offline_miss"] += 1
            raise
        status = int(resp.get("status") or 0)
        cached = bool(resp.get("cached"))
        source = "client_cache" if cached else "network"
        if cached:
            self.stats["search_cache"] += 1
        else:
            self.stats["search_network"] += 1
        self.log(
            {
                "stage": "match",
                "endpoint": "/api/v2.1/films/search-by-keyword",
                "keyword_len": len(keyword or ""),
                "page": page,
                "status": status,
                "source": source,
                "cached": cached,
            }
        )
        raise_if_http_must_stop(status, f"search keyword_len={len(keyword or '')} page={page}")
        return {"status": status, "body": resp.get("body"), "cached": cached, "source": source}


    def _eligible_rematch_cleaned(self, doc: dict, row: Optional[dict] = None) -> bool:
        """True only for a non-unique terminal match whose cleaned search query would change."""
        if not getattr(self.cfg, "rematch_cleaned", False):
            return False
        if not getattr(self.cfg, "title_cleanup", True):
            return False
        if doc.get("unique"):
            return False
        title = (row or {}).get("title") or doc.get("title") or ""
        original = (row or {}).get("original_title") or doc.get("original_title") or ""
        info = combine_title_and_original(title, original)
        if info["changed"]:
            return True
        prev = [s.get("keyword") for s in (doc.get("searches") or []) if s.get("keyword")]
        q = info["cleaned_query"]
        if prev and q and all(normalize_title(k) != normalize_title(q) for k in prev):
            return True
        return False

    def rematch_cleaned_row_nos(self, work: pd.DataFrame, completed: set[int]) -> set[int]:
        """Row numbers in the current window that should be searched again."""
        lo = self.cfg.start or 1
        hi = self.cfg.end or int(work["row_no"].max())
        out: set[int] = set()
        for row_no in sorted(completed):
            if row_no < lo or row_no > hi:
                continue
            path = self.paths.match_row(row_no)
            if not path.is_file():
                continue
            try:
                doc = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            row = work.loc[work["row_no"] == row_no]
            row_d = row.iloc[0].to_dict() if len(row) else None
            if self._eligible_rematch_cleaned(doc, row_d):
                out.add(int(row_no))
        return out

    def match_one(self, row: dict) -> dict:
        row_no = int(row["row_no"])
        item_id = int(row["item_id"])
        title = row.get("title") or ""
        original = row.get("original_title") or ""
        year = year_to_int(row.get("year"))
        manual = self._overrides().get(row_no)
        if manual is not None and (manual.get("item_id") is None or int(manual["item_id"]) == item_id):
            self.stats["match_manual"] += 1
            cleanup = combine_title_and_original(title, original)
            base = self._match_doc(
                row, status="manual", films=[], source="manual", searches=[], terminal=True, cleanup=cleanup
            )
            return apply_manual_kp_override(base, {row_no: manual})
        existing = self.paths.match_row(row_no)
        if existing.is_file():
            try:
                doc = json.loads(existing.read_text(encoding="utf-8"))
                if doc.get("terminal") and not self._eligible_rematch_cleaned(doc, row):
                    self.stats["match_skipped_cached"] += 1
                    return doc
            except (json.JSONDecodeError, OSError):
                pass

        cleanup = combine_title_and_original(title, original)
        if getattr(self.cfg, "title_cleanup", True):
            q_title = cleanup["cleaned_query"] or title
            q_original = cleanup["cleaned_original"] or original
        else:
            q_title, q_original = title, original
            cleanup = {**cleanup, "cleaned_query": title or "", "cleaned_original": original or "",
                       "cleanup_rules": [], "is_accessible_version": False, "changed": False}

        rec = self.klemin_map.get(item_id)
        if rec and klemin_agrees(rec, q_title, q_original, year, self.cfg.year_tol):
            doc = self._match_doc(
                row,
                status="klemin_cache",
                films=[rec],
                source="klemin_cache",
                searches=[],
                cleanup=cleanup,
            )
            self._write_match(doc)
            self.stats["match_klemin"] += 1
            return doc

        twin = self._inherit_canonical_twin(row, cleanup)
        if twin is not None:
            doc = self._match_doc(
                row,
                status="canonical_twin",
                films=[twin],
                source="canonical_twin",
                searches=[],
                cleanup=cleanup,
            )
            self._write_match(doc)
            self.stats["match_canonical_twin"] += 1
            return doc

        searches: list[dict] = []
        all_films: list[dict] = []
        keywords: list[str] = []
        if normalize_title(q_title):
            keywords.append(q_title)
        if normalize_title(q_original) and normalize_title(q_original) != normalize_title(q_title):
            keywords.append(q_original)

        match_status = "no_query"
        if not keywords:
            doc = self._match_doc(row, status="no_title", films=[], source="local", searches=[], cleanup=cleanup)
            self._write_match(doc)
            return doc

        try:
            for kw in keywords:
                page_films: list[dict] = []
                for page in range(1, SEARCH_PAGE_CAP + 1):
                    resp = self._call_search(kw, page)
                    searches.append(
                        {
                            "keyword_kind": "title" if kw == q_title else "original_title",
                            "page": page,
                            "status": resp["status"],
                            "source": resp["source"],
                        }
                    )
                    if resp["status"] == 404:
                        self.stats["match_404"] += 1
                        break
                    if resp["status"] == 400:
                        self.stats["match_http_400"] += 1
                        match_status = "http_400"
                        break
                    if resp["status"] != 200:
                        if resp["status"] not in TERMINAL_HTTP:
                            raise RuntimeError(f"search HTTP {resp['status']} for row_no={row_no}")
                        break
                    films = extract_search_films(resp["body"])
                    page_films.extend(films)
                    all_films.extend(films)
                    hits, match_status = classify_candidates(page_films, q_title, q_original, year, self.cfg.year_tol)
                    pages = search_pages_count(resp["body"]) or 1
                    if is_unique_match(match_status):
                        break
                    if page >= pages:
                        break
                if is_unique_match(match_status):
                    break
        except OfflineUncached:
            doc = self._match_doc(
                row, status="skipped_offline", films=[], source="offline", searches=searches, terminal=False, cleanup=cleanup
            )
            return doc

        if all_films:
            hits, match_status = classify_candidates(all_films, q_title, q_original, year, self.cfg.year_tol)
        elif not searches:
            match_status = "no_query"
        elif match_status == "no_query":
            match_status = "empty_search"

        sources = {s.get("source") for s in searches}
        if "network" in sources:
            source = "network"
        elif "client_cache" in sources:
            source = "client_cache"
        elif searches:
            source = "client_cache"
        else:
            source = "local"

        doc = self._match_doc(row, status=match_status, films=hits if all_films else [], source=source, searches=searches, cleanup=cleanup)
        self._write_match(doc)
        if is_unique_match(match_status):
            self.stats["match_unique"] += 1
        else:
            self.stats["match_not_unique"] += 1
        return doc

    def _match_doc(
        self,
        row: dict,
        status: str,
        films: list[dict],
        source: str,
        searches: list[dict],
        terminal: bool = True,
        cleanup: dict | None = None,
    ) -> dict:
        unique = is_unique_match(status)
        primary = films[0] if unique and films else None
        cleanup = cleanup or row.get("_cleanup") or combine_title_and_original(row.get("title"), row.get("original_title"))
        return {
            "row_no": int(row["row_no"]),
            "item_id": int(row["item_id"]),
            "title": row.get("title") or "",
            "original_title": row.get("original_title") or "",
            "cleaned_query": cleanup.get("cleaned_query") or "",
            "cleaned_original": cleanup.get("cleaned_original") or "",
            "cleanup_rules": list(cleanup.get("cleanup_rules") or []),
            "is_accessible_version": bool(cleanup.get("is_accessible_version")),
            "year": year_to_int(row.get("year")),
            "type": row.get("type"),
            "match_type": status,
            "unique": unique,
            "kp_id": None if primary is None else int(primary["kp_id"]),
            "kp_name_ru": None if primary is None else primary.get("name_ru"),
            "kp_name_original": None if primary is None else (primary.get("name_original") or primary.get("name_en")),
            "kp_year": None if primary is None else primary.get("year"),
            "kp_type": None if primary is None else primary.get("type"),
            "n_candidates": len(films),
            "candidate_kp_ids": [int(f["kp_id"]) for f in films],
            "source": source,
            "searches": searches,
            "terminal": terminal,
            "updated_at_msk": msk_now_iso(),
            "reason": None if unique else status,
        }

    def _write_match(self, doc: dict) -> None:
        atomic_write_json(self.paths.match_row(int(doc["row_no"])), doc)

    def run_match(self, work: Optional[pd.DataFrame] = None) -> dict:
        work = self.load_rows() if work is None else work
        completed = self.completed_match_rows()
        rematch_nos: set[int] = set()
        if getattr(self.cfg, "rematch_cleaned", False):
            rematch_nos = self.rematch_cleaned_row_nos(work, completed)
            completed = completed - rematch_nos
            print(f"rematch-cleaned: reopening {len(rematch_nos)} non-unique rows in window", flush=True)
        order = self.processing_order(work)
        batch = select_batch(
            len(work), completed, self.cfg.batch_size, self.cfg.start, self.cfg.end, order=order
        )
        est = request_estimate(len(batch), already_matched=0, already_reviewed=0)
        print(format_estimate({**est, "n_items": len(batch)}, f"match batch ({len(batch)} rows)"), flush=True)
        print(
            format_estimate(
                request_estimate(len(work), already_matched=len(completed), already_reviewed=0),
                "remaining catalog (match stage, reviews not subtracted here)",
            ),
            flush=True,
        )
        if self.cfg.estimate_only:
            return {
                "estimate_only": True,
                "batch_row_nos": batch,
                "n_completed": len(completed),
                "estimate": est,
                "processing_order": "kion_views_desc,item_id",
            }

        self._probe_official_quota()
        install_signal_handlers(self.stop)
        processed = []
        stopped = False
        try:
            for row_no in batch:
                if self.stop["stop"]:
                    stopped = True
                    break
                row = work.loc[work["row_no"] == row_no].iloc[0].to_dict()
                doc = self.match_one(row)
                processed.append(doc)
                if doc.get("terminal"):
                    completed.add(row_no)
                if self.stop["stop"]:
                    stopped = True
                    break
        except CollectStop as exc:
            write_progress(
                self.paths.match_progress,
                completed,
                extra={"last_batch_size": len(processed), "stats": dict(self.stats), "stop": type(exc).__name__},
            )
            self._write_match_table(completed)
            print(str(exc), flush=True)
            if isinstance(exc, QuotaExceeded):
                print("quota exhausted, continue tomorrow", flush=True)
            raise
        write_progress(
            self.paths.match_progress,
            completed,
            extra={"last_batch_size": len(processed), "stats": dict(self.stats)},
        )
        self._write_match_table(completed)
        summary = {
            "stage": "match",
            "n_worklist": len(work),
            "n_batch": len(batch),
            "n_processed": len(processed),
            "n_completed_total": len(completed),
            "n_unique_in_batch": sum(1 for d in processed if d.get("unique")),
            "stats": dict(self.stats),
            "stopped": stopped,
            "updated_at_msk": msk_now_iso(),
        }
        atomic_write_json(self.paths.match_dir / "last_run.json", summary)
        print(
            f"match done: processed={summary['n_processed']} "
            f"unique_in_batch={summary['n_unique_in_batch']} "
            f"completed_total={summary['n_completed_total']}/{len(work)} "
            f"stats={dict(self.stats)}",
            flush=True,
        )
        if stopped:
            raise SystemExit(130)
        return summary

    def _write_match_table(self, completed: set[int]) -> None:
        rows = []
        for row_no in sorted(completed):
            path = self.paths.match_row(row_no)
            if not path.is_file():
                continue
            try:
                doc = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            doc = self._with_override(doc)
            rows.append(
                {
                    "row_no": doc.get("row_no"),
                    "item_id": doc.get("item_id"),
                    "title": doc.get("title"),
                    "original_title": doc.get("original_title"),
                    "cleaned_query": doc.get("cleaned_query"),
                    "cleaned_original": doc.get("cleaned_original"),
                    "cleanup_rules": doc.get("cleanup_rules"),
                    "is_accessible_version": bool(doc.get("is_accessible_version")),
                    "year": doc.get("year"),
                    "type": doc.get("type"),
                    "match_type": doc.get("match_type"),
                    "unique": bool(doc.get("unique")),
                    "kp_id": doc.get("kp_id"),
                    "kp_name_ru": doc.get("kp_name_ru"),
                    "kp_name_original": doc.get("kp_name_original"),
                    "kp_year": doc.get("kp_year"),
                    "kp_type": doc.get("kp_type"),
                    "source": doc.get("source"),
                    "reason": doc.get("reason"),
                    "n_candidates": doc.get("n_candidates"),
                }
            )
        if not rows:
            return
        frame = pd.DataFrame(rows)
        atomic_write_dataframe(self.paths.match_table, frame)
        atomic_write_dataframe(self.paths.out / "matches.csv", frame)

    def iter_unique_matches(self) -> list[dict]:
        out = []
        row_dir = self.paths.match_dir / "rows"
        if not row_dir.is_dir():
            return out
        for p in sorted(row_dir.glob("*.json")):
            try:
                doc = json.loads(p.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            if doc.get("unique") and doc.get("kp_id") is not None and doc.get("terminal"):
                out.append(self._with_override(doc))
        out.sort(key=lambda d: int(d["row_no"]))
        return out


    def completed_review_rows(self) -> set[int]:
        """Done only when the state file of the current kp_id is complete.

        progress.json is a resume hint. A manual override keeps the same
        row_no in that file, but the old film's completed state must not
        hide the new kp_id.
        """
        done = set()
        seen = set()
        for doc in self.iter_unique_matches():
            row_no = int(doc["row_no"])
            seen.add(row_no)
            kp_id = int(doc["kp_id"])
            state_path = self.paths.review_page_state(kp_id)
            if not state_path.is_file():
                continue
            try:
                st = json.loads(state_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            if st.get("complete"):
                done.add(row_no)
        for row_no in completed_from_progress(self.paths.review_progress()):
            if row_no not in seen:
                done.add(row_no)
        return done

    def _call_reviews(self, kp_id: int, page: int) -> dict:
        self.stats["review_calls"] += 1
        resp = self.client().get_reviews(kp_id, page=page, order="DATE_DESC")
        status = int(resp.get("status") or 0)
        cached = bool(resp.get("cached"))
        source = "client_cache" if cached else "network"
        if cached:
            self.stats["review_cache"] += 1
        else:
            self.stats["review_network"] += 1
        self.log(
            {
                "stage": "reviews",
                "endpoint": f"/api/v2.2/films/{kp_id}/reviews",
                "kp_id": kp_id,
                "page": page,
                "status": status,
                "source": source,
                "cached": cached,
            }
        )
        raise_if_http_must_stop(status, f"reviews kp_id={kp_id} page={page}")
        return {"status": status, "body": resp.get("body"), "cached": cached, "source": source}

    def reviews_one(self, match: dict) -> dict:
        kp_id = int(match["kp_id"])
        kion_item_id = int(match["item_id"])
        row_no = int(match["row_no"])
        state_path = self.paths.review_page_state(kp_id)
        state = {
            "kp_id": kp_id,
            "kion_item_id": kion_item_id,
            "row_no": row_no,
            "pages_fetched": [],
            "complete": False,
            "total": None,
            "total_pages": None,
            "http_404": False,
        }
        if state_path.is_file():
            try:
                state.update(json.loads(state_path.read_text(encoding="utf-8")))
            except (json.JSONDecodeError, OSError):
                pass
        if state.get("complete"):
            self.stats["review_skipped_cached"] += 1
            return state

        fetched = {int(p) for p in state.get("pages_fetched") or []}
        page = 1
        total_pages = state.get("total_pages") or 1
        rows_acc: list[dict] = []
        film_path = self.paths.review_film(kp_id)
        if film_path.is_file():
            try:
                prev = json.loads(film_path.read_text(encoding="utf-8"))
                rows_acc = list(prev.get("reviews") or [])
            except (json.JSONDecodeError, OSError):
                rows_acc = []

        seen_ids = {r.get("review_id") for r in rows_acc if r.get("review_id") is not None}
        page_cap = self.cfg.review_page_cap
        try:
            while page <= (total_pages or 1):
                if page_cap is not None and page > int(page_cap):
                    # Leave incomplete so a later uncapped run can resume remaining pages.
                    break
                if page in fetched:
                    page += 1
                    continue
                if self.stop["stop"]:
                    break
                resp = self._call_reviews(kp_id, page)
                if resp["status"] == 404:
                    state["http_404"] = True
                    state["complete"] = True
                    state["total"] = 0
                    state["total_pages"] = 0
                    self.stats["review_404"] += 1
                    break
                if resp["status"] == 400:
                    state["http_400"] = True
                    state["complete"] = True
                    state["http_status"] = 400
                    self.stats["review_http_400"] += 1
                    break
                if resp["status"] != 200:
                    if resp["status"] not in TERMINAL_HTTP:
                        raise RuntimeError(f"reviews HTTP {resp['status']} for kp_id={kp_id} page={page}")
                    state["complete"] = True
                    state["http_status"] = resp["status"]
                    break
                body = resp["body"]
                total, pages = review_total_pages(body)
                if total is not None:
                    state["total"] = total
                if pages is not None:
                    state["total_pages"] = pages
                    total_pages = pages
                for item in iter_review_items(body):
                    rec = parse_review_row(item, kp_id, kion_item_id, self.salt)
                    rec.pop("author", None)
                    rec.pop("author_name", None)
                    if rec["review_id"] is not None and rec["review_id"] in seen_ids:
                        continue
                    if rec["review_id"] is not None:
                        seen_ids.add(rec["review_id"])
                    rows_acc.append(rec)
                fetched.add(page)
                state["pages_fetched"] = sorted(fetched)
                state["source"] = resp["source"]
                atomic_write_json(
                    film_path,
                    {
                        "kp_id": kp_id,
                        "kion_item_id": kion_item_id,
                        "row_no": row_no,
                        "total": state.get("total"),
                        "total_pages": state.get("total_pages"),
                        "reviews": rows_acc,
                        "updated_at_msk": msk_now_iso(),
                    },
                )
                atomic_write_json(state_path, {**state, "complete": False, "updated_at_msk": msk_now_iso()})
                page += 1
                if state.get("total_pages") and page > int(state["total_pages"]):
                    break
            if state.get("http_404") or (
                state.get("total_pages") is not None
                and set(range(1, int(state["total_pages"]) + 1)).issubset(fetched)
            ) or (state.get("total_pages") == 0):
                state["complete"] = True
            elif state.get("total_pages") is None and fetched:
                state["complete"] = True
                state["total_pages"] = max(fetched)
        except OfflineUncached:
            state["complete"] = False
            state["skipped_offline"] = True
            atomic_write_json(state_path, {**state, "updated_at_msk": msk_now_iso()})
            return state

        state["n_reviews"] = len(rows_acc)
        state["updated_at_msk"] = msk_now_iso()
        atomic_write_json(state_path, state)
        if state.get("complete"):
            atomic_write_json(
                film_path,
                {
                    "kp_id": kp_id,
                    "kion_item_id": kion_item_id,
                    "row_no": row_no,
                    "total": state.get("total"),
                    "total_pages": state.get("total_pages"),
                    "reviews": rows_acc,
                    "updated_at_msk": msk_now_iso(),
                },
            )
        return state

    def run_reviews(self, work: Optional[pd.DataFrame] = None) -> dict:
        work = self.load_rows() if work is None else work
        unique = self.iter_unique_matches()
        if self.cfg.start is not None or self.cfg.end is not None:
            lo = self.cfg.start or 1
            hi = self.cfg.end or len(work)
            unique = [m for m in unique if lo <= int(m["row_no"]) <= hi]
        completed = self.completed_review_rows()
        pending = [m for m in unique if int(m["row_no"]) not in completed]
        if self.cfg.start is None and self.cfg.end is None:
            order = {r: i for i, r in enumerate(self.processing_order(work))}
            pending = sorted(pending, key=lambda m: (order.get(int(m["row_no"]), 10**12), int(m["row_no"])))
            batch = pending[: self.cfg.batch_size]
        else:
            batch = pending
        already_reviewed = len(completed)
        est = request_estimate(len(batch), already_matched=len(batch), already_reviewed=0)
        est["match_requests_typical"] = 0
        est["match_requests_range"] = [0, 0]
        est["total_requests_typical"] = est["review_requests_typical"]
        print(format_estimate(est, f"reviews batch ({len(batch)} matched films)"), flush=True)
        print(
            format_estimate(
                request_estimate(len(work), already_matched=len(unique), already_reviewed=already_reviewed),
                "full catalog (using matches known so far)",
            ),
            flush=True,
        )
        if self.cfg.estimate_only:
            return {"estimate_only": True, "n_batch": len(batch), "n_pending": len(pending)}

        self._probe_official_quota()
        install_signal_handlers(self.stop)
        processed = []
        stopped = False
        try:
            for match in batch:
                if self.stop["stop"]:
                    stopped = True
                    break
                try:
                    state = self.reviews_one(match)
                except OfflineUncached:
                    break
                processed.append(state)
                if state.get("complete"):
                    completed.add(int(match["row_no"]))
                if self.stop["stop"]:
                    stopped = True
                    break
        except CollectStop as exc:
            write_progress(
                self.paths.review_progress(),
                completed,
                extra={"last_batch_size": len(processed), "stats": dict(self.stats), "stop": type(exc).__name__},
            )
            print(str(exc), flush=True)
            if isinstance(exc, QuotaExceeded):
                print("quota exhausted, continue tomorrow", flush=True)
            raise
        write_progress(
            self.paths.review_progress(),
            completed,
            extra={"last_batch_size": len(processed), "stats": dict(self.stats)},
        )
        summary = {
            "stage": "reviews",
            "n_unique_matches": len(unique),
            "n_batch": len(batch),
            "n_processed": len(processed),
            "n_completed_total": len(completed),
            "stats": dict(self.stats),
            "stopped": stopped,
            "updated_at_msk": msk_now_iso(),
        }
        atomic_write_json(self.paths.reviews_dir / "last_run.json", summary)
        print(
            f"reviews done: processed={summary['n_processed']} "
            f"completed_total={summary['n_completed_total']} stats={dict(self.stats)}",
            flush=True,
        )
        if stopped:
            raise SystemExit(130)
        return summary

    def iter_review_film_docs(self, row_nos: Optional[set[int]] = None):
        d = self.paths.reviews_dir / "films"
        if not d.is_dir():
            return
        for p in sorted(d.glob("*.json")):
            try:
                doc = json.loads(p.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            if row_nos is not None and int(doc.get("row_no") or 0) not in row_nos:
                continue
            yield doc

    def load_all_reviews(self, row_nos: Optional[set[int]] = None) -> list[dict]:
        rows: list[dict] = []
        for doc in self.iter_review_film_docs(row_nos):
            for rec in doc.get("reviews") or []:
                rec = dict(rec)
                rec.pop("author", None)
                rec.pop("author_name", None)
                rec.pop("_author_name", None)
                rows.append(rec)
        return rows

    def load_all_match_docs(self, row_nos: Optional[set[int]] = None) -> list[dict]:
        out = []
        row_dir = self.paths.match_dir / "rows"
        if not row_dir.is_dir():
            return out
        for p in sorted(row_dir.glob("*.json")):
            try:
                doc = json.loads(p.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            if row_nos is not None and int(doc.get("row_no") or 0) not in row_nos:
                continue
            if doc.get("terminal"):
                out.append(self._with_override(doc))
        return out

    def run_build(self, work: Optional[pd.DataFrame] = None) -> dict:
        work = self.load_rows() if work is None else work
        row_nos = None
        if self.cfg.start is not None or self.cfg.end is not None:
            lo = self.cfg.start or 1
            hi = self.cfg.end or len(work)
            row_nos = set(range(lo, hi + 1))
        matches = apply_publish_holds(self.load_all_match_docs(row_nos), self._holds())
        print("=== request estimate: build (offline, 0 API requests) ===", flush=True)

        from kp_collect.build_io import ParquetBatchWriter, slim_review, TEXT_COLUMNS
        from kp_collect.film_cards import attach_film_ratings

        film_cards = self._film_cards()

        holds = self._holds()
        rejected = rejected_kp_ids_from_overrides(self._overrides())
        rejected.update(int(h["rejected_kp_id"]) for h in holds)
        cmap, group_records, canonical_report = build_canonical_kp_map(work, matches)
        aliases = titles_by_canonical(matches, cmap)
        slice_end = self.cfg.end or (max((m.get("row_no") or 0) for m in matches) if matches else 0)
        slice_start = self.cfg.start or 1
        canonical_report["slice_1_200"] = slice_duplicate_report(group_records, 1, 200)
        if slice_end:
            canonical_report["slice"] = slice_duplicate_report(group_records, slice_start, int(slice_end))
        cmap_frame = pd.DataFrame(group_records)
        if len(cmap_frame):
            atomic_write_dataframe(self.paths.out / "canonical_kp_map.parquet", cmap_frame)
            atomic_write_dataframe(self.paths.out / "canonical_kp_map.csv", cmap_frame)

        meta_cols = [
            "review_id",
            "kp_id",
            "canonical_kp_id",
            "kion_item_id",
            "sentiment",
            "date",
            "author_hash",
            "author_is_anonymous",
            "author_score",
            "author_score_source",
            "title",
            "text_len",
            "positive_rating",
            "negative_rating",
            "film_rating",
            "film_rating_votes",
            "rating_imdb",
            "rating_film_critics",
            "split",
        ]
        full_cols = meta_cols + [c for c in ("text_raw", "text", "text_masked") if c not in meta_cols]
        reviews: list[dict] = []
        by_film: dict[int, list[dict]] = defaultdict(list)
        text_path = self.paths.out / "reviews_text.parquet"
        full_path = self.paths.out / "reviews_full.parquet"
        with ParquetBatchWriter(text_path, columns=TEXT_COLUMNS) as text_w, ParquetBatchWriter(
            full_path, columns=full_cols
        ) as full_w:
            for doc in self.iter_review_film_docs(row_nos):
                raw_rows = []
                for rec in doc.get("reviews") or []:
                    rec = dict(rec)
                    rec.pop("author", None)
                    rec.pop("author_name", None)
                    rec.pop("_author_name", None)
                    raw_rows.append(rec)
                raw_rows = filter_reviews_against_matches(raw_rows, matches, rejected)
                annotated, group_records, canonical_report = annotate_reviews_for_build(
                    raw_rows,
                    matches,
                    work,
                    salt=self.salt,
                    cmap=cmap,
                    group_records=group_records,
                    creport=canonical_report,
                    aliases=aliases,
                    accumulate_report=True,
                )
                annotated = attach_film_ratings(annotated, film_cards)
                if annotated:
                    full_w.write_rows(annotated)
                    text_w.write_rows(annotated)
                for rec in annotated:
                    film = rec.get("canonical_kp_id") if rec.get("canonical_kp_id") is not None else rec.get("kp_id")
                    by_film[int(film)].append(rec)
                    reviews.append(slim_review(rec))

        meta = pd.DataFrame(reviews)
        if len(meta):
            for col in meta_cols:
                if col not in meta.columns:
                    meta[col] = None
            meta = drop_raw_author_columns(meta)
            atomic_write_dataframe(self.paths.out / "reviews_metadata.parquet", meta[meta_cols])
            atomic_write_dataframe(self.paths.out / "reviews_metadata.csv", meta[meta_cols])
        elif not (self.paths.out / "reviews_metadata.parquet").is_file():
            empty = pd.DataFrame({c: [] for c in meta_cols})
            atomic_write_dataframe(self.paths.out / "reviews_metadata.parquet", empty)
            atomic_write_dataframe(self.paths.out / "reviews_metadata.csv", empty)

        sampled = sample_texts_by_film(
            by_film,
            min_n=self.cfg.texts_min,
            max_n=self.cfg.texts_max,
            min_chars=self.cfg.min_text_chars,
        )
        # Drop per-film texts now that the sample is taken; reviews holds metadata only.
        by_film.clear()
        if sampled:
            sframe = drop_raw_author_columns(pd.DataFrame(sampled))
            atomic_write_dataframe(self.paths.out / "texts_sample.parquet", sframe)
            atomic_write_dataframe(self.paths.out / "texts_sample.csv", sframe)

        pairs = build_author_pairs(reviews, cap=self.cfg.pair_cap)
        leak = assert_no_canonical_item_leak(reviews, pairs=pairs, group_records=group_records)
        pframe = pd.DataFrame(
            pairs,
            columns=[
                "author_hash",
                "kp_id_a",
                "kp_id_b",
                "canonical_kp_id_a",
                "canonical_kp_id_b",
                "kion_item_id_a",
                "kion_item_id_b",
                "date_a",
                "date_b",
                "split",
            ],
        )
        atomic_write_dataframe(self.paths.out / "author_pairs.parquet", pframe)
        atomic_write_dataframe(self.paths.out / "author_pairs.csv", pframe)

        diag = author_signal_report(reviews)
        audit = effective_size_audit(reviews, matches, n_catalog=len(work), pairs=pairs)
        audit["n_texts_sample"] = len(sampled)
        audit["texts_min"] = self.cfg.texts_min
        audit["texts_max"] = self.cfg.texts_max
        audit["min_text_chars"] = self.cfg.min_text_chars
        audit["pair_cap"] = self.cfg.pair_cap
        audit["canonical"] = canonical_report
        audit["canonical_leak_check"] = leak
        n_score_sample = sum(1 for r in sampled if author_score_present(r.get("author_score")))
        audit["n_texts_sample_with_author_score"] = n_score_sample
        match_types = Counter(m.get("match_type") for m in matches)
        # Refresh matches table with canonical_kp_id (no new API calls).
        if matches:
            mframe = pd.DataFrame(matches)
            item_to_canon = {
                int(r["item_id"]): r.get("canonical_kp_id")
                for r in group_records
                if r.get("item_id") is not None
            }
            if "item_id" in mframe.columns:
                mframe["canonical_kp_id"] = mframe["item_id"].map(
                    lambda x: item_to_canon.get(int(x)) if pd.notna(x) else None
                )
            match_cols = [
                "row_no",
                "item_id",
                "title",
                "original_title",
                "cleaned_query",
                "cleaned_original",
                "cleanup_rules",
                "is_accessible_version",
                "year",
                "type",
                "match_type",
                "unique",
                "kp_id",
                "canonical_kp_id",
                "kp_name_ru",
                "kp_name_original",
                "kp_year",
                "kp_type",
                "source",
                "reason",
                "n_candidates",
            ]
            keep = [c for c in match_cols if c in mframe.columns]
            atomic_write_dataframe(self.paths.out / "matches.parquet", mframe[keep])
            atomic_write_dataframe(self.paths.out / "matches.csv", mframe[keep])
        summary = {
            "stage": "build",
            "n_worklist": len(work),
            "n_match_docs": len(matches),
            "match_type_counts": dict(match_types),
            "n_reviews": len(reviews),
            "n_reviews_train": audit["n_reviews_train"],
            "n_reviews_val": audit["n_reviews_val"],
            "n_reviews_test": audit["n_reviews_test"],
            "n_texts_sample": len(sampled),
            "n_pairs": len(pairs),
            "n_anonymous_placeholder": diag.get("n_anonymous_placeholder"),
            "author_diagnostics": diag,
            "effective_size_audit": audit,
            "canonical": canonical_report,
            "updated_at_msk": msk_now_iso(),
            "network_requests": 0,
        }
        atomic_write_json(self.paths.out / "build_summary.json", summary)
        atomic_write_json(self.paths.out / "author_diagnostics.json", diag)
        atomic_write_json(self.paths.out / "audit.json", audit)
        sl = canonical_report.get("slice") or {}
        print(
            f"build done: reviews={len(reviews)} "
            f"train={audit['n_reviews_train']} val={audit['n_reviews_val']} "
            f"test={audit['n_reviews_test']} texts_sample={len(sampled)} "
            f"pairs={len(pairs)} unique_matches={audit['n_unique_matches']}/{len(work)} "
            f"anon={diag.get('n_anonymous_placeholder')} "
            f"dup_groups_in_slice={sl.get('n_duplicate_groups_within_slice')} "
            f"twins_later={sl.get('n_slice_items_with_twins_later')}",
            flush=True,
        )
        return summary

    def run_publish(self, published: Path, work: Optional[pd.DataFrame] = None) -> dict:
        """Append new reviews and recompute derived tables from the current config.

        Does not re-hash a stored author name. A known service-nick hash is
        cleared. Split, the text sample, and author pairs are pure functions
        of the spliced reviews, so a later ``build`` of the same cache matches.
        Holds keep a rejected kp_id out without assigning a replacement.
        A second run with no new review_id and no config change is a no-op.
        """
        published = Path(published)
        if not (published / "reviews_full.parquet").is_file():
            raise FileNotFoundError(f"published reviews not found in {published}")
        from kp_collect.film_cards import RATING_COLUMNS, attach_film_ratings
        work = self.load_rows() if work is None else work
        by_row = {int(h["row_no"]): h for h in self._holds()}
        for hold in load_publish_holds(published / "manual_kp_holds.csv"):
            by_row[int(hold["row_no"])] = hold
        holds = list(by_row.values())
        rejected = rejected_kp_ids_from_overrides(self._overrides())
        rejected.update(int(h["rejected_kp_id"]) for h in holds)
        matches = apply_publish_holds(self.load_all_match_docs(), holds)
        print("=== request estimate: publish (offline, 0 API requests) ===", flush=True)

        cmap, group_records, canonical_report = build_canonical_kp_map(work, matches)
        aliases = titles_by_canonical(matches, cmap)
        old_map = pd.read_parquet(published / "canonical_kp_map.parquet")
        new_map = pd.DataFrame(group_records)
        merged_map, n_canon_filled = fill_empty_canonical(old_map, new_map)
        # New reviews use the merged assignment, not a rebuilt id for an old item.
        merged_cmap = {
            int(rec["item_id"]): int(rec["canonical_kp_id"])
            for rec in merged_map.to_dict("records")
            if _item_int(rec.get("item_id")) is not None
            and _item_int(rec.get("canonical_kp_id")) is not None
        }

        old_full = pd.read_parquet(published / "reviews_full.parquet")
        old_ids = {int(x) for x in old_full["review_id"].dropna().tolist()}
        old_hash = {
            int(rec["review_id"]): rec.get("author_hash")
            for rec in old_full[["review_id", "author_hash"]].to_dict("records")
        }
        placeholders = placeholder_author_hashes(self.salt)
        prepared: list[dict] = []
        for doc in self.iter_review_film_docs():
            raw_rows = []
            for rec in doc.get("reviews") or []:
                rec = dict(rec)
                rec.pop("author", None)
                rec.pop("author_name", None)
                raw_rows.append(rec)
            raw_rows = filter_reviews_against_matches(raw_rows, matches, rejected)
            for rec in raw_rows:
                rid = _item_int(rec.get("review_id"))
                if rid is None or rid in old_ids:
                    continue
                prepared.append(prepare_new_review(rec, merged_cmap, aliases, placeholders))

        meta_cols = list(pd.read_parquet(published / "reviews_metadata.parquet").columns)
        text_cols = list(pd.read_parquet(published / "reviews_text.parquet").columns)
        full_cols = list(old_full.columns)
        full, n_added = splice_by_review_id(old_full, prepared, full_cols)
        if n_added:
            # Existing hashes must stay, except a known service-nick hash may clear.
            check = full.loc[full["review_id"].isin(old_ids), ["review_id", "author_hash"]]
            for rec in check.to_dict("records"):
                rid = int(rec["review_id"])
                before = old_hash[rid]
                after = rec.get("author_hash")
                before_empty = not author_hash_present(before)
                after_empty = not author_hash_present(after)
                if before_empty and after_empty:
                    continue
                if before == after:
                    continue
                if after_empty and before in placeholders:
                    continue
                raise RuntimeError(f"publish changed author_hash for review_id {rid}")

        if rejected and len(full) and "kp_id" in full.columns:
            drop = full["kp_id"].map(lambda v: _item_int(v) in rejected)
            full = full.loc[~drop].reset_index(drop=True)
        cleared = full.to_dict("records")
        for rec in cleared:
            clear_placeholder_hash(rec, placeholders)
        cleared = attach_film_ratings(cleared, self._film_cards())
        full = refresh_splits(pd.DataFrame(cleared))
        for col in RATING_COLUMNS:
            if col not in full.columns:
                full[col] = None
            if col not in meta_cols:
                meta_cols.append(col)

        meta = full[meta_cols] if len(full) else full
        text = full[text_cols] if len(full) else full.reindex(columns=text_cols)
        by_film: dict[int, list[dict]] = defaultdict(list)
        for rec in full.to_dict("records"):
            film = rec.get("canonical_kp_id") if rec.get("canonical_kp_id") is not None else rec.get("kp_id")
            film_id = _item_int(film)
            if film_id is None:
                continue
            by_film[film_id].append(rec)
        old_sample = pd.read_parquet(published / "texts_sample.parquet")
        sampled = sample_texts_by_film(
            by_film,
            min_n=self.cfg.texts_min,
            max_n=self.cfg.texts_max,
            min_chars=self.cfg.min_text_chars,
        )
        sample = drop_raw_author_columns(pd.DataFrame(sampled)) if sampled else old_sample.iloc[0:0].copy()
        n_sample_added = int(len(sample) - len(old_sample))
        old_pairs = pd.read_parquet(published / "author_pairs.parquet")
        pairs = build_author_pairs(full.to_dict("records"), cap=self.cfg.pair_cap)
        n_pairs_added = int(len(pairs) - len(old_pairs))
        old_matches = pd.read_parquet(published / "matches.parquet")
        match_cols = list(old_matches.columns)
        have_rows = {int(x) for x in old_matches["row_no"].dropna().tolist()}
        new_match_rows = []
        for doc in matches:
            row_no = _item_int(doc.get("row_no"))
            if row_no is None or row_no in have_rows:
                continue
            item = _item_int(doc.get("item_id"))
            doc = dict(doc)
            doc["canonical_kp_id"] = merged_cmap.get(item) if item is not None else None
            row = {}
            for col in match_cols:
                value = doc.get(col)
                if isinstance(value, (list, dict)):
                    value = str(value)
                row[col] = value
            new_match_rows.append(row)
        matches_frame = old_matches
        if new_match_rows:
            matches_frame = pd.concat(
                [old_matches, pd.DataFrame(new_match_rows, columns=match_cols)],
                ignore_index=True,
            )
        held_rows = {int(h["row_no"]) for h in holds}
        if held_rows and len(matches_frame) and "row_no" in matches_frame.columns:
            for idx in matches_frame.index:
                row_no = _item_int(matches_frame.at[idx, "row_no"])
                if row_no not in held_rows:
                    continue
                if "unique" in matches_frame.columns:
                    matches_frame.at[idx, "unique"] = False
                if "kp_id" in matches_frame.columns:
                    matches_frame.at[idx, "kp_id"] = None
                if "match_type" in matches_frame.columns:
                    matches_frame.at[idx, "match_type"] = "held"
                if "source" in matches_frame.columns:
                    matches_frame.at[idx, "source"] = "hold"

        reviews = full.to_dict("records")
        pair_frame = pd.DataFrame(pairs, columns=list(old_pairs.columns))
        diag = author_signal_report(reviews)
        audit = effective_size_audit(reviews, matches, n_catalog=len(work), pairs=pairs)
        audit["n_texts_sample"] = int(len(sample))
        audit["texts_min"] = self.cfg.texts_min
        audit["texts_max"] = self.cfg.texts_max
        audit["min_text_chars"] = self.cfg.min_text_chars
        audit["pair_cap"] = self.cfg.pair_cap
        audit["canonical"] = canonical_report
        audit["publish"] = {
            "n_reviews_added": n_added,
            "n_match_rows_added": len(new_match_rows),
            "n_texts_sample_added": n_sample_added,
            "n_pairs_added": n_pairs_added,
            "n_canonical_filled": n_canon_filled,
            "n_holds": len(holds),
            "existing_author_hash_unchanged": True,
        }
        summary = {
            "stage": "publish",
            "n_worklist": len(work),
            "n_match_docs": len(matches),
            "match_type_counts": dict(Counter(m.get("match_type") for m in matches)),
            "n_reviews": len(reviews),
            "n_reviews_added": n_added,
            "n_reviews_train": audit["n_reviews_train"],
            "n_reviews_val": audit["n_reviews_val"],
            "n_reviews_test": audit["n_reviews_test"],
            "n_texts_sample": int(len(sample)),
            "n_texts_sample_added": n_sample_added,
            "n_pairs": len(pairs),
            "n_pairs_added": n_pairs_added,
            "n_anonymous_placeholder": diag.get("n_anonymous_placeholder"),
            "author_diagnostics": diag,
            "effective_size_audit": audit,
            "updated_at_msk": msk_now_iso(),
            "network_requests": 0,
        }
        atomic_write_dataframe(published / "reviews_full.parquet", full)
        atomic_write_dataframe(published / "reviews_metadata.parquet", meta[meta_cols])
        atomic_write_dataframe(published / "reviews_metadata.csv", meta[meta_cols])
        atomic_write_dataframe(published / "reviews_text.parquet", text)
        atomic_write_dataframe(published / "texts_sample.parquet", sample)
        atomic_write_dataframe(published / "texts_sample.csv", sample)
        atomic_write_dataframe(published / "author_pairs.parquet", pair_frame)
        atomic_write_dataframe(published / "author_pairs.csv", pair_frame)
        atomic_write_dataframe(published / "matches.parquet", matches_frame)
        atomic_write_dataframe(published / "matches.csv", matches_frame)
        atomic_write_dataframe(published / "canonical_kp_map.parquet", merged_map)
        atomic_write_dataframe(published / "canonical_kp_map.csv", merged_map)
        atomic_write_json(published / "build_summary.json", summary)
        atomic_write_json(published / "author_diagnostics.json", diag)
        atomic_write_json(published / "audit.json", audit)
        print(
            f"publish done: added_reviews={n_added} added_matches={len(new_match_rows)} "
            f"added_texts={n_sample_added} added_pairs={n_pairs_added} "
            f"reviews={len(reviews)} pairs={len(pairs)} "
            f"anon={diag.get('n_anonymous_placeholder')} holds={len(holds)}",
            flush=True,
        )
        return summary

    def _film_cards(self) -> dict[int, dict]:
        from kp_collect.film_cards import index_cached_film_cards

        return index_cached_film_cards(Path(self.cfg.root) / "dataset" / "raw" / "api_cache")

    def collected_review_kp_ids(self) -> list[int]:
        ids: list[int] = []
        seen: set[int] = set()
        for doc in self.iter_review_film_docs():
            kp_id = _item_int(doc.get("kp_id"))
            if kp_id is None or kp_id in seen:
                continue
            seen.add(kp_id)
            ids.append(kp_id)
        return ids

    def run_film_cards(self) -> dict:
        """Fetch only film cards that are not already cached. Does not re-hash.

        Offline reads the cache and writes the card table. It does not open a
        socket. Review likes are not copied into film_rating.
        """
        from kp_collect.film_cards import fetch_missing_film_cards, index_cached_film_cards

        wanted = self.collected_review_kp_ids()
        cache = Path(self.cfg.root) / "dataset" / "raw" / "api_cache"
        indexed = index_cached_film_cards(cache)
        n_fetched = 0
        if not self.cfg.offline:
            stats = fetch_missing_film_cards(self.client(), wanted, indexed)
            n_fetched = int(stats["n_fetched"])
            indexed = index_cached_film_cards(cache)
            for kp_id, card in stats["fetched"].items():
                indexed.setdefault(int(kp_id), card)
        rows = [indexed[kp_id] for kp_id in wanted if kp_id in indexed]
        frame = pd.DataFrame(rows)
        if len(frame):
            atomic_write_dataframe(self.paths.out / "film_cards.parquet", frame)
            atomic_write_dataframe(self.paths.out / "film_cards.csv", frame)
        missing = [kp_id for kp_id in wanted if kp_id not in indexed]
        summary = {
            "stage": "film-cards",
            "n_wanted": len(wanted),
            "n_cached": len(wanted) - len(missing),
            "n_missing": len(missing),
            "n_fetched": n_fetched,
            "network_requests": 0 if self.cfg.offline else n_fetched,
            "offline": bool(self.cfg.offline),
            "updated_at_msk": msk_now_iso(),
        }
        atomic_write_json(self.paths.out / "film_cards_summary.json", summary)
        print(
            f"film-cards: wanted={len(wanted)} cached={summary['n_cached']} "
            f"missing={len(missing)} fetched={n_fetched} offline={bool(self.cfg.offline)}",
            flush=True,
        )
        return summary

    def run_estimate(self, work: Optional[pd.DataFrame] = None) -> dict:
        work = self.load_rows() if work is None else work
        n = len(work)
        completed_m = self.completed_match_rows()
        unique = self.iter_unique_matches()
        completed_r = self.completed_review_rows()
        order = self.processing_order(work)
        match_batch = select_batch(
            n, completed_m, self.cfg.batch_size, self.cfg.start, self.cfg.end, order=order
        )
        pending_r = [m for m in unique if int(m["row_no"]) not in completed_r]
        first100 = request_estimate(min(100, n))
        batch_est = request_estimate(len(match_batch))
        full = request_estimate(n, already_matched=len(completed_m), already_reviewed=len(completed_r))
        print(format_estimate(first100, "first 100 worklist rows (smoke test)"), flush=True)
        print(
            format_estimate(batch_est, f"next match batch ({len(match_batch)} rows, batch-size={self.cfg.batch_size})"),
            flush=True,
        )
        print(format_estimate(full, "full catalog, remaining + planned reviews"), flush=True)
        print(
            f"  reviews currently pending among known unique matches: {len(pending_r)} "
            f"(this reviews batch would take {min(len(pending_r), self.cfg.batch_size)})",
            flush=True,
        )
        return {
            "first_100": first100,
            "next_match_batch": batch_est,
            "full_catalog": full,
            "n_worklist": n,
            "n_match_completed": len(completed_m),
            "n_unique_matches": len(unique),
            "n_reviews_completed": len(completed_r),
        }


# ---------------------------------------------------------------------------

def run_cleanup_report(cfg: CollectConfig) -> dict:
    """Offline report: how many worklist titles change after suffix cleanup."""
    work = load_worklist(cfg.worklist)
    summary = report_worklist_cleanup(work.to_dict(orient="records"))
    changed = summary["rows"]
    by_rule = summary["by_rule"]
    would_requery = []
    paths = Paths(cfg.out)
    for rec in changed:
        row_no = int(rec["row_no"])
        if row_no > 200:
            continue
        path = paths.match_row(row_no)
        status = ""
        unique_ok = False
        if path.is_file():
            try:
                doc = json.loads(path.read_text(encoding="utf-8"))
                status = str(doc.get("match_type") or doc.get("status") or "")
                unique_ok = bool(doc.get("unique")) or is_unique_match(status)
            except (OSError, ValueError):
                status = "unreadable"
        else:
            status = "no_match_file"
        if not unique_ok:
            would_requery.append({
                "row_no": row_no,
                "item_id": rec["item_id"],
                "title": rec["title"],
                "cleaned_query": rec["cleaned_query"],
                "rules": list(rec.get("cleanup_rules") or []),
                "status": status,
                "is_accessible_version": rec["is_accessible_version"],
            })
    report = {
        "n_worklist": summary["n_rows"],
        "n_changed": summary["n_changed"],
        "n_accessible": summary["n_accessible"],
        "by_rule": by_rule,
        "n_unmatched_1_200_new_query": len(would_requery),
        "unmatched_1_200_new_query": would_requery,
    }
    print(
        f"cleanup dry-run: worklist={report['n_worklist']} changed={report['n_changed']} "
        f"accessible={report['n_accessible']} by_rule={by_rule}",
        flush=True,
    )
    print(f"rows 1-200 unmatched that would get a new query: {len(would_requery)}", flush=True)
    for rec in would_requery:
        print(
            f"  r{rec['row_no']}: {rec['title']!r} -> {rec['cleaned_query']!r}  "
            f"[{','.join(rec['rules'])}]  status={rec['status']}",
            flush=True,
        )
    return report


# CLI
# ---------------------------------------------------------------------------


def add_shared_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--worklist", type=Path, default=DEFAULT_WORKLIST, help=f"CSV work list (default {DEFAULT_WORKLIST})")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"output directory (default {DEFAULT_OUT})")
    p.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH,
        help="rows (or matched films, for reviews) to process this run (default 100; later runs can use 1000)",
    )
    p.add_argument("--start", type=int, default=None, help="1-based worklist row_no to start at (inclusive)")
    p.add_argument("--end", type=int, default=None, help="1-based worklist row_no to stop at (inclusive)")
    p.add_argument(
        "--rate",
        type=float,
        default=DEFAULT_RATE,
        help=f"max requests per second, capped at {MAX_RATE:g} (default {DEFAULT_RATE:g})",
    )
    p.add_argument("--year-tol", type=int, default=YEAR_TOL)
    p.add_argument("--klemin-dir", type=Path, default=DEFAULT_KLEMIN, help="klemin_resolve output to reuse unique matches from")
    p.add_argument("--kion-key", type=Path, default=DEFAULT_KION_KEY)
    p.add_argument("--kion-interactions", type=Path, default=DEFAULT_KION_INTER)
    p.add_argument(
        "--daily-budget",
        type=int,
        default=None,
        help=(
            "optional local request cap (default: unlimited). The run stops on "
            "HTTP 402 / quota 429 and on official used>=limit, logs used/limit "
            "to quota_log, and exits with 'quota exhausted, continue tomorrow'. "
            "A 1000-item batch is not blocked by any internal cap."
        ),
    )
    p.add_argument(
        "--review-page-cap",
        type=int,
        default=None,
        help="optional max review pages per film (default: unlimited; do not cap popular films)",
    )
    p.add_argument("--offline", action="store_true", help="never open a network client; uncached rows are skipped")
    p.add_argument("--estimate-only", action="store_true", help="print request estimates and exit without fetching")
    p.add_argument("--salt", type=Path, default=None, help="author-hash salt; default is dataset/author_hash_salt.txt when that file exists")
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--texts-min", type=int, default=TEXTS_MIN)
    p.add_argument("--texts-max", type=int, default=TEXTS_MAX)
    p.add_argument("--pair-cap", type=int, default=PAIR_CAP)
    p.add_argument("--min-text-chars", type=int, default=MIN_TEXT_CHARS)
    p.add_argument(
        "--no-title-cleanup",
        action="store_true",
        help="debug only: search with the raw Kion title, including suffixes such as «с тифлокомментарием»",
    )
    p.add_argument(
        "--rematch-cleaned",
        action="store_true",
        help="re-open non-unique matches in this start/end window whose cleaned query differs, and search again (does not touch unique matches or rows outside the window)",
    )


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.split("Usage:")[0].strip(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_wl = sub.add_parser("worklist", help="write the fixed ordered CSV of Kion catalog items")
    p_wl.add_argument("--worklist", type=Path, default=DEFAULT_WORKLIST)
    p_wl.add_argument("--kion-key", type=Path, default=DEFAULT_KION_KEY)
    p_wl.add_argument("--kion-interactions", type=Path, default=DEFAULT_KION_INTER)

    for name, help_ in (
        ("match", "match Kion items to Kinopoisk ids"),
        ("reviews", "fetch reviews for uniquely matched ids"),
        ("film-cards", "fetch missing film cards for collected ids; join happens in build and publish"),
        ("build", "build metadata, text sample, pairs, audits (no API)"),
        ("publish", "append new cached rows into the published tables without re-hashing"),
        ("estimate", "print request estimates for the worklist and the next batch"),
        ("cleanup-report", "offline dry-run of title-suffix cleanup (no API, no rematch)"),
    ):
        sp = sub.add_parser(name, help=help_)
        add_shared_args(sp)
        if name == "publish":
            sp.add_argument(
                "--published",
                type=Path,
                default=ROOT / "dataset" / "kinopoisk",
                help="published tables to append into (default dataset/kinopoisk)",
            )

    return parser.parse_args(argv)


def cfg_from_args(args: argparse.Namespace) -> CollectConfig:
    rate = float(args.rate)
    if rate <= 0 or rate > MAX_RATE:
        raise SystemExit(f"--rate must be in (0, {MAX_RATE:g}]")
    if args.batch_size <= 0:
        raise SystemExit("--batch-size must be a positive integer")
    return CollectConfig(
        out=args.out,
        worklist=args.worklist,
        key_path=args.kion_key,
        interactions_path=args.kion_interactions,
        klemin_dir=args.klemin_dir,
        batch_size=args.batch_size,
        start=args.start,
        end=args.end,
        rate=rate,
        year_tol=args.year_tol,
        daily_budget=args.daily_budget,
        review_page_cap=getattr(args, "review_page_cap", None),
        offline=args.offline,
        estimate_only=args.estimate_only,
        texts_min=args.texts_min,
        texts_max=args.texts_max,
        pair_cap=args.pair_cap,
        min_text_chars=args.min_text_chars,
        salt_path=resolve_salt_path(args.salt, args.root),
        root=args.root,
        title_cleanup=not getattr(args, "no_title_cleanup", False),
        rematch_cleaned=bool(getattr(args, "rematch_cleaned", False)),
    )


def main(argv: Optional[list[str]] = None, client: Any = None, salt: Optional[bytes] = None) -> dict:
    args = parse_args(argv)
    if args.cmd == "worklist":
        meta = write_worklist(args.worklist, args.kion_key, args.kion_interactions)
        print(
            f"worklist written: {meta['path']}  rows={meta['n_rows']} "
            f"(films={meta['n_films']}, series={meta['n_series']})  "
            f"order={meta['order']}",
            flush=True,
        )
        return meta

    cfg = cfg_from_args(args)
    if getattr(args, "salt", None) is None:
        action = align_local_salt(cfg.salt_path, cfg.root)
        if action == "rewrote":
            print(
                "salt: .salt disagreed with dataset/author_hash_salt.txt; "
                "rewrote .salt to the corpus salt",
                flush=True,
            )
    collector = UnofficialCollector(cfg, client=client, salt=salt)
    try:
        if args.cmd == "cleanup-report":
            return run_cleanup_report(cfg)
        if args.cmd == "estimate":
            return collector.run_estimate()
        if args.cmd == "match":
            return collector.run_match()
        if args.cmd == "reviews":
            return collector.run_reviews()
        if args.cmd == "film-cards":
            return collector.run_film_cards()
        if args.cmd == "build":
            return collector.run_build()
        if args.cmd == "publish":
            return collector.run_publish(args.published)
    except CollectStop as exc:
        print(str(exc), flush=True)
        if isinstance(exc, QuotaExceeded):
            print("quota exhausted, continue tomorrow", flush=True)
        raise SystemExit(int(getattr(exc, "exit_code", EXIT_QUOTA)))
    raise SystemExit(f"unknown command: {args.cmd}")


if __name__ == "__main__":
    main()
