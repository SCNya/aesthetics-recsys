#!/usr/bin/env python3
"""Resolve Klemin Kinopoisk film IDs and match them to the Kion catalog.

For each selected Klemin film ID, fetch title / original title / year / type
from the unofficial API (GET /api/v2.2/films/{id}) and match to Kion items
by normalized title (or original title) and year ±1.

The API token is read from /workspace/kp/.kp_token and is never printed
or written to logs.

Already-fetched IDs are stored as one JSON file per id under --out/film_cache/
and are never requested again (including 404 / no-data). The run is
resumable: state is written atomically; Ctrl+C finishes the current id,
writes outputs, and exits.

Usage:
  /workspace/kp/venv/bin/python /workspace/kp/scripts/klemin_resolve_match.py \\
      --limit 100 --rate 5 --out /workspace/kp/raw/ext_datasets/klemin_resolve

  # same command again: zero new network requests if the cache is intact
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import signal
import sys
import unicodedata
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Optional
from zoneinfo import ZoneInfo

import pandas as pd

from collect_utils import resolve_project_root

ROOT = resolve_project_root()
sys.path.insert(0, str(ROOT))

from kp_client import KPApiError, KPClient, QuotaExceeded, _msk_now  # noqa: E402

MSK = ZoneInfo("Europe/Moscow")
DEFAULT_KLEMIN = ROOT / "dataset" / "raw" / "ext_datasets" / "klemin" / "dataset"
DEFAULT_KION_KEY = ROOT / "dataset" / "kion" / "item_matching_key.parquet"
DEFAULT_KION_INTER = ROOT / "dataset" / "kion" / "interactions.parquet"
DEFAULT_OUT = ROOT / "dataset" / "raw" / "ext_datasets" / "klemin_resolve"
MAX_RATE = 5.0
YEAR_TOL = 1
PUNCT_RE = re.compile(r"[^\w\s]+", flags=re.UNICODE)
SPACE_RE = re.compile(r"\s+")
FNAME_RE = re.compile(r"^(\d+)-(\d+)\.txt$")
TERMINAL_STATUSES = {200, 404, 401, 403, 400}


class GracefulStop(Exception):
    """Raised after a SIGINT/SIGTERM so the current id can be saved."""


def normalize_title(s) -> str:
    """Same rule as notes/process_datasets.py and kion_title_year_dryrun."""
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


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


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
    line = json.dumps(record, ensure_ascii=False, default=str) + "\n"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line)


# ----- Klemin index ---------------------------------------------------------


def load_klemin_index(klemin_dir: Path) -> pd.DataFrame:
    rows: dict[int, dict[str, int]] = {}
    if not klemin_dir.is_dir():
        raise FileNotFoundError(f"Klemin dataset not found: {klemin_dir}")
    for folder in ("pos", "neg", "neu"):
        d = klemin_dir / folder
        if not d.is_dir():
            continue
        for name in os.listdir(d):
            m = FNAME_RE.match(name)
            if not m:
                continue
            mid = int(m.group(1))
            rec = rows.get(mid)
            if rec is None:
                rec = {"kp_id": mid, "n_pos": 0, "n_neg": 0, "n_neu": 0, "n_reviews": 0}
                rows[mid] = rec
            rec[f"n_{folder}"] += 1
            rec["n_reviews"] += 1
    if not rows:
        raise RuntimeError(f"no Klemin review files under {klemin_dir}")
    frame = pd.DataFrame(rows.values()).sort_values("kp_id").reset_index(drop=True)
    return frame


def select_ids(
    all_ids: list[int],
    limit: int,
    sample: str,
    seed: int,
    previous: Optional[dict],
) -> tuple[list[int], dict]:
    if previous:
        prev_ids = [int(x) for x in previous.get("selected_ids") or []]
        same = (
            previous.get("sample") == sample
            and int(previous.get("seed", -1)) == int(seed)
            and int(previous.get("limit", -1)) == int(limit)
            and len(prev_ids) == limit
        )
        if same:
            return prev_ids, {
                "reused_selection": True,
                "sample": sample,
                "seed": seed,
                "limit": limit,
            }
    if limit > len(all_ids):
        raise ValueError(f"--limit {limit} exceeds the number of Klemin ids ({len(all_ids)})")
    if sample == "sorted":
        chosen = sorted(all_ids)[:limit]
    elif sample == "random":
        rng = random.Random(seed)
        chosen = sorted(rng.sample(all_ids, limit))
    else:
        raise ValueError("sample must be 'sorted' or 'random'")
    return chosen, {
        "reused_selection": False,
        "sample": sample,
        "seed": seed,
        "limit": limit,
    }


# ----- Kion matching --------------------------------------------------------


class KionMatcher:
    def __init__(self, key_path: Path, interactions_path: Path, year_tol: int = YEAR_TOL):
        key = pd.read_parquet(key_path)
        inter = pd.read_parquet(interactions_path, columns=["item_id"])
        self.year_tol = int(year_tol)
        self.catalog_ids = set(inter["item_id"].astype(int).unique())
        self.n_items = int(len(key))
        self.n_catalog = len(self.catalog_ids)
        self.n_catalog_films = int(
            key.loc[
                key["item_id"].isin(self.catalog_ids) & (key["content_type"] == "film"),
                "item_id",
            ].nunique()
        )
        self.lut_title_y = self._year_lut(key, "title_norm")
        self.lut_orig_y = self._year_lut(key, "title_orig_norm")
        self.lut_title = self._title_lut(key, "title_norm")
        self.lut_orig = self._title_lut(key, "title_orig_norm")

    @staticmethod
    def _year_lut(frame: pd.DataFrame, col: str) -> dict[tuple[str, int], list[dict]]:
        lut: dict[tuple[str, int], list[dict]] = defaultdict(list)
        sub = frame[(frame[col].fillna("") != "") & (frame["year"].notna())]
        for row in sub.itertuples(index=False):
            lut[(getattr(row, col), int(row.year))].append(KionMatcher._hit(row, col))
        return lut

    @staticmethod
    def _title_lut(frame: pd.DataFrame, col: str) -> dict[str, list[dict]]:
        lut: dict[str, list[dict]] = defaultdict(list)
        sub = frame[frame[col].fillna("") != ""]
        for row in sub.itertuples(index=False):
            lut[getattr(row, col)].append(KionMatcher._hit(row, col))
        return lut

    @staticmethod
    def _hit(row, matched_on: str) -> dict:
        year = int(row.year) if pd.notna(row.year) else None
        return {
            "item_id": int(row.item_id),
            "content_type": row.content_type,
            "title": row.title,
            "title_orig": None if (row.title_orig is None or (isinstance(row.title_orig, float) and pd.isna(row.title_orig))) else row.title_orig,
            "year": year,
            "matched_on": matched_on,
        }

    @staticmethod
    def _dedupe(hits: list[dict]) -> list[dict]:
        seen: set[int] = set()
        out: list[dict] = []
        for h in hits:
            if h["item_id"] not in seen:
                seen.add(h["item_id"])
                out.append(h)
        return out

    def match(self, name_ru: Optional[str], name_original: Optional[str], year: Optional[int]) -> tuple[list[dict], str]:
        title_norm = normalize_title(name_ru)
        orig_norm = normalize_title(name_original)
        if not title_norm and not orig_norm:
            return [], "no_title"
        if year is None:
            hits = self._dedupe(
                self.lut_title.get(title_norm, []) + self.lut_orig.get(orig_norm, [])
                + self.lut_orig.get(title_norm, []) + self.lut_title.get(orig_norm, [])
            )
            if not hits:
                return [], "no_year_or_empty_title" if not (title_norm or orig_norm) else "title_only_no_year"
            if len(hits) == 1:
                return hits, "title_only_no_year"
            return hits, "title_only_no_year_ambiguous"

        y = int(year)
        # Prefer Russian title, then original; exact year, then ±1.
        for label, lut, norm, exact in (
            ("title_norm+year", self.lut_title_y, title_norm, True),
            ("title_orig_norm+year", self.lut_orig_y, orig_norm, True),
            ("title_norm+year_pm1", self.lut_title_y, title_norm, False),
            ("title_orig_norm+year_pm1", self.lut_orig_y, orig_norm, False),
        ):
            if not norm:
                continue
            if exact:
                hits = self._dedupe(lut.get((norm, y), []))
            else:
                hits = []
                for dy in range(-self.year_tol, self.year_tol + 1):
                    if dy == 0:
                        continue
                    hits.extend(lut.get((norm, y + dy), []))
                hits = self._dedupe(hits)
            if not hits:
                continue
            if len(hits) == 1:
                return hits, label
            return hits, label + "_ambiguous"

        title_hits = self._dedupe(
            self.lut_title.get(title_norm, []) + self.lut_orig.get(orig_norm, [])
            + self.lut_orig.get(title_norm, []) + self.lut_title.get(orig_norm, [])
        )
        if title_hits:
            return title_hits, "title_only_year_mismatch"
        return [], "no_match"


def is_unique_year_match(status: str) -> bool:
    if "ambiguous" in status or "mismatch" in status or "no_year" in status:
        return False
    return status.startswith("title_norm+year") or status.startswith("title_orig_norm+year")


# ----- API cache ------------------------------------------------------------


def cache_path(out_dir: Path, kp_id: int) -> Path:
    return out_dir / "film_cache" / f"{int(kp_id)}.json"


def load_cached_film(out_dir: Path, kp_id: int) -> Optional[dict]:
    path = cache_path(out_dir, kp_id)
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    status = doc.get("status")
    if status in TERMINAL_STATUSES or doc.get("terminal") is True:
        return doc
    return None


def extract_film_fields(body: Any) -> dict:
    if not isinstance(body, dict):
        return {
            "name_ru": None,
            "name_en": None,
            "name_original": None,
            "year": None,
            "type": None,
            "start_year": None,
            "end_year": None,
            "reviews_count_api": None,
            "imdb_id": None,
            "web_url": None,
            "is_series": None,
        }
    year = year_to_int(body.get("year"))
    if year is None:
        year = year_to_int(body.get("startYear"))
    return {
        "name_ru": body.get("nameRu") or body.get("name"),
        "name_en": body.get("nameEn"),
        "name_original": body.get("nameOriginal"),
        "year": year,
        "type": body.get("type"),
        "start_year": year_to_int(body.get("startYear")),
        "end_year": year_to_int(body.get("endYear")),
        "reviews_count_api": body.get("reviewsCount"),
        "imdb_id": body.get("imdbId"),
        "web_url": body.get("webUrl"),
        "is_series": body.get("serial") if body.get("serial") is not None else body.get("isSeries"),
    }


def classify_api_result(status: Optional[int], body: Any) -> str:
    if status == 404:
        return "api_404"
    if status is None:
        return "api_error"
    if status != 200:
        return f"api_http_{status}"
    fields = extract_film_fields(body)
    if not fields.get("name_ru") and not fields.get("name_original") and fields.get("year") is None:
        return "api_no_data"
    return "ok"


# ----- run ------------------------------------------------------------------


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("Usage:")[0].strip())
    p.add_argument("--limit", type=int, default=100, help="number of Klemin film IDs to resolve (default 100)")
    p.add_argument("--rate", type=float, default=MAX_RATE, help=f"max requests per second, capped at {MAX_RATE:g} (default {MAX_RATE:g})")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"output directory (default {DEFAULT_OUT})")
    p.add_argument("--sample", choices=("sorted", "random"), default="random", help="deterministic selection of IDs (default: random with --seed)")
    p.add_argument("--seed", type=int, default=42, help="RNG seed for --sample random (default 42)")
    p.add_argument("--klemin-dir", type=Path, default=DEFAULT_KLEMIN)
    p.add_argument("--kion-key", type=Path, default=DEFAULT_KION_KEY)
    p.add_argument("--kion-interactions", type=Path, default=DEFAULT_KION_INTER)
    p.add_argument("--root", type=Path, default=ROOT, help="project root (token, salt, api_cache); env KP_ROOT also works")
    p.add_argument("--year-tol", type=int, default=YEAR_TOL)
    return p.parse_args(argv)


def install_signal_handlers(flag: dict) -> None:
    def handler(signum, _frame):
        flag["stop"] = True
        flag["signum"] = signum
        # Do not raise from the handler; the loop checks the flag after each id.

    signal.signal(signal.SIGINT, handler)
    signal.signal(signal.SIGTERM, handler)


def build_outputs(
    rows: list[dict],
    matcher: KionMatcher,
    klemin_index: pd.DataFrame,
    selection_meta: dict,
    stats: dict,
    out_dir: Path,
) -> dict:
    index_map = klemin_index.set_index("kp_id")
    film_rows = []
    pair_rows = []
    for row in rows:
        kp_id = int(row["kp_id"])
        idx = index_map.loc[kp_id] if kp_id in index_map.index else None
        n_reviews = int(idx["n_reviews"]) if idx is not None else 0
        n_pos = int(idx["n_pos"]) if idx is not None else 0
        n_neg = int(idx["n_neg"]) if idx is not None else 0
        n_neu = int(idx["n_neu"]) if idx is not None else 0
        hits = row.get("hits") or []
        status = row["match_type"]
        unique = is_unique_year_match(status)
        catalog_hits = [h for h in hits if h["item_id"] in matcher.catalog_ids]
        film_rows.append(
            {
                "kp_id": kp_id,
                "name_ru": row.get("name_ru"),
                "name_original": row.get("name_original"),
                "name_en": row.get("name_en"),
                "year": row.get("year"),
                "type": row.get("type"),
                "start_year": row.get("start_year"),
                "end_year": row.get("end_year"),
                "is_series": row.get("is_series"),
                "reviews_count_api": row.get("reviews_count_api"),
                "klemin_n_reviews": n_reviews,
                "klemin_n_pos": n_pos,
                "klemin_n_neg": n_neg,
                "klemin_n_neu": n_neu,
                "api_status": row.get("api_status"),
                "http_status": row.get("http_status"),
                "source": row.get("source"),
                "match_type": status,
                "unique_year_match": unique,
                "n_kion_items": len(hits),
                "n_kion_catalog": len(catalog_hits),
                "kion_item_id": hits[0]["item_id"] if len(hits) == 1 else None,
                "kion_item_ids": ",".join(str(h["item_id"]) for h in hits),
                "kion_titles": " | ".join(
                    f"{h['item_id']}:{h['content_type']}:{h['title']}/{h['year']}"
                    for h in hits
                ),
                "kion_in_catalog": bool(catalog_hits) if hits else False,
            }
        )
        if unique:
            for h in hits:
                pair_rows.append(
                    {
                        "kp_id": kp_id,
                        "kion_item_id": h["item_id"],
                        "content_type": h["content_type"],
                        "kion_title": h["title"],
                        "kion_title_orig": h.get("title_orig"),
                        "kion_year": h["year"],
                        "kp_year": row.get("year"),
                        "match_type": status,
                        "in_catalog": h["item_id"] in matcher.catalog_ids,
                        "klemin_n_reviews": n_reviews,
                    }
                )

    films_df = pd.DataFrame(film_rows)
    pairs_df = pd.DataFrame(pair_rows) if pair_rows else pd.DataFrame(
        columns=[
            "kp_id", "kion_item_id", "content_type", "kion_title",
            "kion_title_orig", "kion_year", "kp_year", "match_type",
            "in_catalog", "klemin_n_reviews",
        ]
    )

    n = len(films_df)
    unique_mask = films_df["unique_year_match"] if n else pd.Series([], dtype=bool)
    n_unique = int(unique_mask.sum()) if n else 0
    reviews_matched = int(films_df.loc[unique_mask, "klemin_n_reviews"].sum()) if n else 0
    reviews_selected = int(films_df["klemin_n_reviews"].sum()) if n else 0
    kion_ids = set(pairs_df.loc[pairs_df["in_catalog"], "kion_item_id"].tolist()) if len(pairs_df) else set()
    kion_films = set(
        pairs_df.loc[pairs_df["in_catalog"] & (pairs_df["content_type"] == "film"), "kion_item_id"].tolist()
    ) if len(pairs_df) else set()
    status_counts = films_df["match_type"].value_counts().to_dict() if n else {}
    api_counts = films_df["api_status"].value_counts().to_dict() if n else {}

    summary = {
        "written_at_msk": _msk_now().isoformat(timespec="seconds"),
        "selection": selection_meta,
        "n_selected": n,
        "n_api_ok": int((films_df["api_status"] == "ok").sum()) if n else 0,
        "n_api_404": int((films_df["api_status"] == "api_404").sum()) if n else 0,
        "n_api_no_data": int((films_df["api_status"] == "api_no_data").sum()) if n else 0,
        "api_status_counts": api_counts,
        "match_type_counts": status_counts,
        "n_unique_year_matches": n_unique,
        "match_rate_unique_year": round(n_unique / n, 4) if n else None,
        "klemin_reviews_in_sample": reviews_selected,
        "klemin_reviews_on_matched_films": reviews_matched,
        "share_of_sample_reviews_on_matched_films": (
            round(reviews_matched / reviews_selected, 4) if reviews_selected else None
        ),
        "unique_kion_catalog_items": len(kion_ids),
        "unique_kion_catalog_films": len(kion_films),
        "kion_catalog_size": matcher.n_catalog,
        "kion_catalog_films": matcher.n_catalog_films,
        "sample_catalog_item_coverage": round(len(kion_ids) / matcher.n_catalog, 6) if matcher.n_catalog else None,
        "requests": {
            "network": int(stats.get("network", 0)),
            "film_cache_hits": int(stats.get("film_cache", 0)),
            "client_cache_hits": int(stats.get("client_cache", 0)),
            "errors_retried": int(stats.get("errors_retried", 0)),
        },
        "stopped_early": bool(stats.get("stopped_early", False)),
    }

    # Naive extrapolation, with caveats stored next to the numbers.
    klemin_n_films = int(len(klemin_index))
    klemin_n_reviews = int(klemin_index["n_reviews"].sum())
    if n and n_unique is not None:
        summary["extrapolation"] = {
            "method": (
                f"linear scale from a {selection_meta.get('sample')} sample "
                f"of {n} / {klemin_n_films} Klemin ids"
                + (f" (seed={selection_meta.get('seed')})" if selection_meta.get('sample') == 'random' else "")
            ),
            "klemin_films_total": klemin_n_films,
            "klemin_reviews_total": klemin_n_reviews,
            "est_klemin_films_unique_year_match": round(n_unique / n * klemin_n_films, 1),
            "est_klemin_reviews_on_matched_films": (
                round(reviews_matched / reviews_selected * klemin_n_reviews, 1)
                if reviews_selected
                else None
            ),
            "naive_est_kion_catalog_items": round(len(kion_ids) / n * klemin_n_films, 1),
            "naive_est_catalog_item_coverage_pct": (
                round(100.0 * (len(kion_ids) / n * klemin_n_films) / matcher.n_catalog, 2)
                if matcher.n_catalog
                else None
            ),
            "caveats": [
                "This is a sample of Klemin film IDs, not of the Kion catalog.",
                "Linear scaling of unique Kion items ignores collisions when the sample grows, so catalog coverage is an optimistic upper-bound-ish sketch, not a measurement.",
                "Klemin is frozen around 2020 and is a different set from Kion; 2019–2021 Kion hits are often missing.",
                "Unique year-match rate among Klemin IDs is not the same as the share of the 15,706 Kion items that have at least one Klemin review.",
                "n=100 is small; treat the interval as wide.",
            ],
        }

    atomic_write_dataframe(out_dir / "klemin_kion_films.parquet", films_df)
    atomic_write_dataframe(out_dir / "klemin_kion_films.csv", films_df)
    atomic_write_dataframe(out_dir / "klemin_kion_matches.parquet", pairs_df)
    atomic_write_dataframe(out_dir / "klemin_kion_matches.csv", pairs_df)
    atomic_write_json(out_dir / "summary.json", summary)
    return summary


def print_summary(summary: dict) -> None:
    sel = summary.get("selection") or {}
    req = summary.get("requests") or {}
    print("\n=== summary ===")
    print(
        f"sample={sel.get('sample')} seed={sel.get('seed')} "
        f"limit={sel.get('limit')} reused_selection={sel.get('reused_selection')}"
    )
    print(
        f"resolved={summary.get('n_selected')}  "
        f"api_ok={summary.get('n_api_ok')}  "
        f"api_404={summary.get('n_api_404')}  "
        f"unique_year_matches={summary.get('n_unique_year_matches')}  "
        f"match_rate={summary.get('match_rate_unique_year')}"
    )
    print("match_type_counts:", json.dumps(summary.get("match_type_counts"), ensure_ascii=False))
    print(
        f"Klemin reviews in sample: {summary.get('klemin_reviews_in_sample')}; "
        f"on uniquely matched films: {summary.get('klemin_reviews_on_matched_films')}"
    )
    print(
        f"unique Kion catalog items: {summary.get('unique_kion_catalog_items')} "
        f"(films {summary.get('unique_kion_catalog_films')}) "
        f"of {summary.get('kion_catalog_size')}"
    )
    print(
        f"requests this run: network={req.get('network')}  "
        f"film_cache={req.get('film_cache_hits')}  "
        f"client_cache={req.get('client_cache_hits')}"
    )
    ext = summary.get("extrapolation") or {}
    if ext:
        print(
            "naive scale-up: "
            f"~{ext.get('est_klemin_films_unique_year_match')} Klemin films would unique-match; "
            f"~{ext.get('est_klemin_reviews_on_matched_films')} reviews on those films; "
            f"~{ext.get('naive_est_catalog_item_coverage_pct')}% of the Kion catalog "
            "(see caveats in summary.json)"
        )


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    if args.limit <= 0:
        print("--limit must be a positive integer", file=sys.stderr)
        return 2
    if args.rate <= 0 or args.rate > MAX_RATE:
        print(f"--rate must be in (0, {MAX_RATE:g}]", file=sys.stderr)
        return 2

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "film_cache").mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "api_log.jsonl"
    state_path = out_dir / "state.json"
    selection_path = out_dir / "selection.json"
    index_path = out_dir / "klemin_index.parquet"

    print(f"loading Klemin index from {args.klemin_dir} ...", flush=True)
    if index_path.is_file():
        klemin_index = pd.read_parquet(index_path)
        print(f"  reused {index_path} ({len(klemin_index)} films)", flush=True)
    else:
        klemin_index = load_klemin_index(args.klemin_dir)
        atomic_write_dataframe(index_path, klemin_index)
        print(f"  {len(klemin_index)} films, {int(klemin_index['n_reviews'].sum())} reviews", flush=True)

    prev_selection = None
    if selection_path.is_file():
        prev_selection = json.loads(selection_path.read_text(encoding="utf-8"))

    all_ids = [int(x) for x in klemin_index["kp_id"].tolist()]
    selected, sel_meta = select_ids(all_ids, args.limit, args.sample, args.seed, prev_selection)
    selection_doc = {
        "sample": args.sample,
        "seed": args.seed,
        "limit": args.limit,
        "n_klemin_films": len(all_ids),
        "selected_ids": selected,
        "year_tol": args.year_tol,
        "updated_at_msk": _msk_now().isoformat(timespec="seconds"),
        **{k: v for k, v in sel_meta.items() if k != "sample"},
    }
    # Keep sample in both places; sel_meta also has sample.
    selection_doc["sample"] = args.sample
    selection_doc["reused_selection"] = bool(sel_meta.get("reused_selection"))
    atomic_write_json(selection_path, selection_doc)
    print(
        f"selection: {args.sample} n={len(selected)} "
        f"seed={args.seed} reused={sel_meta.get('reused_selection')} "
        f"id_range=[{selected[0]}, {selected[-1]}]",
        flush=True,
    )

    print(f"loading Kion matching key from {args.kion_key} ...", flush=True)
    matcher = KionMatcher(args.kion_key, args.kion_interactions, year_tol=args.year_tol)
    print(
        f"  {matcher.n_items} items, {matcher.n_catalog} in the interaction catalog "
        f"({matcher.n_catalog_films} films)",
        flush=True,
    )

    # Client: token stays in memory, is redacted in logs, never printed here.
    # session_budget caps this process at --limit live requests.
    client = KPClient(root=args.root, max_rps=float(args.rate), session_budget=int(args.limit))
    used_before = client.requests_used_today()

    stop = {"stop": False, "signum": None}
    install_signal_handlers(stop)

    stats = {
        "network": 0,
        "film_cache": 0,
        "client_cache": 0,
        "errors_retried": 0,
        "stopped_early": False,
        "used_before": used_before,
    }
    results_by_id: dict[int, dict] = {}

    # Resume: reuse rows already written to the films parquet for completed ids,
    # but always re-match from cache so a matcher change is applied locally
    # without new requests.
    try:
        for i, kp_id in enumerate(selected, start=1):
            if stop["stop"]:
                stats["stopped_early"] = True
                print(f"\nstop requested ({stop['signum']}); writing outputs after {i - 1} ids", flush=True)
                break

            cached = load_cached_film(out_dir, kp_id)
            source = None
            http_status = None
            body: Any = None

            if cached is not None:
                source = "film_cache"
                http_status = cached.get("status")
                body = cached.get("body")
                stats["film_cache"] += 1
            else:
                try:
                    resp = client.get_film(kp_id)
                except QuotaExceeded as exc:
                    print(f"quota exceeded: {exc}", file=sys.stderr)
                    stats["stopped_early"] = True
                    break
                except KPApiError as exc:
                    # 5xx/429 after retries: do not store as terminal.
                    append_jsonl(
                        log_path,
                        {
                            "ts_msk": _msk_now().isoformat(timespec="seconds"),
                            "kp_id": kp_id,
                            "endpoint": f"/api/v2.2/films/{kp_id}",
                            "source": "network",
                            "status": exc.status,
                            "cached": False,
                            "error": str(exc),
                        },
                    )
                    stats["errors_retried"] += 1
                    print(f"[{i}/{len(selected)}] {kp_id}: API error {exc.status}, not cached", flush=True)
                    continue
                http_status = resp.get("status")
                body = resp.get("body")
                if resp.get("cached"):
                    source = "client_cache"
                    stats["client_cache"] += 1
                else:
                    source = "network"
                    stats["network"] += 1
                terminal = http_status in TERMINAL_STATUSES
                cache_doc = {
                    "kp_id": kp_id,
                    "status": http_status,
                    "terminal": terminal,
                    "source": source,
                    "fetched_at_msk": _msk_now().isoformat(timespec="seconds"),
                    "body": body if isinstance(body, (dict, list, str, int, float, type(None))) else str(type(body)),
                }
                if terminal:
                    atomic_write_json(cache_path(out_dir, kp_id), cache_doc)

            api_status = classify_api_result(http_status, body)
            fields = extract_film_fields(body if api_status in {"ok", "api_no_data"} else None)
            if api_status == "ok":
                hits, match_type = matcher.match(
                    fields.get("name_ru"),
                    fields.get("name_original") or fields.get("name_en"),
                    fields.get("year"),
                )
            else:
                hits, match_type = [], api_status

            # Mark catalog membership on hits for later reporting.
            for h in hits:
                h["in_catalog"] = h["item_id"] in matcher.catalog_ids

            row = {
                "kp_id": kp_id,
                "api_status": api_status,
                "http_status": http_status,
                "source": source,
                "match_type": match_type,
                "hits": hits,
                **fields,
            }
            results_by_id[kp_id] = row

            append_jsonl(
                log_path,
                {
                    "ts_msk": _msk_now().isoformat(timespec="seconds"),
                    "kp_id": kp_id,
                    "endpoint": f"/api/v2.2/films/{kp_id}",
                    "source": source,
                    "status": http_status,
                    "cached": source != "network",
                    "api_status": api_status,
                    "match_type": match_type,
                    "n_kion_items": len(hits),
                },
            )

            if i == 1 or i % 10 == 0 or i == len(selected):
                name = fields.get("name_ru") or fields.get("name_original") or ""
                print(
                    f"[{i}/{len(selected)}] {kp_id} {name!r} ({fields.get('year')}) "
                    f"{api_status}/{match_type} via {source}",
                    flush=True,
                )

            # Lightweight resumable state (ids only; cache holds the payloads).
            atomic_write_json(
                state_path,
                {
                    "updated_at_msk": _msk_now().isoformat(timespec="seconds"),
                    "limit": args.limit,
                    "sample": args.sample,
                    "seed": args.seed,
                    "completed_ids": [int(x) for x in results_by_id.keys()],
                    "n_completed": len(results_by_id),
                    "network": stats["network"],
                    "film_cache": stats["film_cache"],
                    "client_cache": stats["client_cache"],
                },
            )
    except Exception:
        # Save whatever we have, then re-raise.
        if results_by_id:
            rows = [results_by_id[i] for i in selected if i in results_by_id]
            try:
                build_outputs(rows, matcher, klemin_index, selection_doc, stats, out_dir)
            except Exception as exc:
                print(f"warning: could not write partial outputs: {exc}", file=sys.stderr)
        raise

    rows = [results_by_id[i] for i in selected if i in results_by_id]
    stats["used_after"] = client.requests_used_today()
    stats["quota_delta"] = stats["used_after"] - used_before
    if not rows:
        print("no rows resolved; nothing to write", file=sys.stderr)
        return 1

    summary = build_outputs(rows, matcher, klemin_index, selection_doc, stats, out_dir)
    summary["requests"]["quota_used_before"] = used_before
    summary["requests"]["quota_used_after"] = stats["used_after"]
    summary["requests"]["quota_delta"] = stats["quota_delta"]
    atomic_write_json(out_dir / "summary.json", summary)
    print_summary(summary)
    print(f"\noutputs in {out_dir}")
    print("  klemin_kion_films.parquet / .csv")
    print("  klemin_kion_matches.parquet / .csv")
    print("  summary.json  selection.json  state.json  api_log.jsonl  film_cache/")
    if stats["stopped_early"]:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
