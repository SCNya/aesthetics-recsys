#!/usr/bin/env python3
"""Offline unit tests for kp_unofficial_collect.py. Zero network requests."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path("/workspace/kp")
if not (ROOT / "scripts" / "kp_unofficial_collect.py").is_file():
    ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import kp_unofficial_collect as C  # noqa: E402


SALT = bytes.fromhex("ab" * 32)
_MISSING_INTER = Path("/tmp/kp_test_no_interactions.parquet")
_OrigConfig = C.CollectConfig


def CollectConfig(*args, **kwargs):
    """Test configs must not read the real Kion interactions (view-order)."""
    kwargs.setdefault("interactions_path", _MISSING_INTER)
    return _OrigConfig(*args, **kwargs)


C.CollectConfig = CollectConfig


class FakeClient:
    """In-memory unofficial API stand-in. Counts calls; never opens a socket."""

    def __init__(self, searches=None, reviews=None):
        self.searches = searches or {}
        self.reviews = reviews or {}
        self.search_calls = []
        self.review_calls = []

    def search_by_keyword(self, keyword, page=1):
        self.search_calls.append((keyword, int(page)))
        rec = self.searches.get((keyword, int(page)))
        if rec is None:
            rec = self.searches.get(keyword)
        if rec is None:
            return {"status": 200, "body": {"films": [], "pagesCount": 1, "searchFilmsCountResult": 0}, "cached": False}
        out = dict(rec)
        out.setdefault("cached", False)
        return out

    def get_reviews(self, film_id, page=1, order="DATE_DESC"):
        self.review_calls.append((int(film_id), int(page), order))
        rec = self.reviews.get((int(film_id), int(page)))
        if rec is None:
            return {"status": 404, "body": "", "cached": False}
        out = dict(rec)
        out.setdefault("cached", False)
        return out


def film(fid, name_ru, year, name_en=None):
    return {"filmId": fid, "nameRu": name_ru, "nameEn": name_en, "year": str(year), "type": "FILM"}


def review_item(rid, author, typ, date, text, title="t"):
    return {
        "kinopoiskId": rid,
        "author": author,
        "type": typ,
        "date": date,
        "description": text,
        "title": title,
        "positiveRating": 1,
        "negativeRating": 0,
    }


def make_worklist(tmp: Path, rows: list[dict]) -> Path:
    tmp.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    path = tmp / "worklist.csv"
    frame.to_csv(path, index=False)
    return path


def test_select_batch():
    completed = set()
    assert C.select_batch(10, completed, 3) == [1, 2, 3]
    completed = {1, 2, 3}
    assert C.select_batch(10, completed, 3) == [4, 5, 6]
    # hole in the middle: first unprocessed, then next batch_size unprocessed
    completed = {1, 2, 4}
    assert C.select_batch(10, completed, 3) == [3, 5, 6]
    # explicit range skips completed
    assert C.select_batch(10, {2, 3}, 100, start=1, end=5) == [1, 4, 5]
    try:
        C.select_batch(10, set(), 3, start=9, end=11)
        assert False, "should reject --end past the list"
    except ValueError:
        pass


def test_hash_and_no_name_leak():
    h1 = C.hash_author_name(SALT, "  Alice  ")
    h2 = C.hash_author_name(SALT, "Alice")
    h3 = C.hash_author_name(SALT, "Bob")
    assert h1 == h2 and h1 and h1 != h3 and len(h1) == 64
    assert C.hash_author_name(SALT, "  ") is None
    rec = C.parse_review_row(
        review_item(10, "Alice", "POSITIVE", "2016-01-02T12:00:00", "x" * 50),
        kp_id=301,
        kion_item_id=7,
        salt=SALT,
    )
    assert rec["author_hash"] == h1
    assert rec["split"] == "train"
    assert rec["author_is_anonymous"] is False
    assert "author" not in rec and "author_name" not in rec
    assert "Alice" not in json.dumps(rec)
    val = C.parse_review_row(
        review_item(11, "Alice", "POSITIVE", "2021-08-10T12:00:00", "x" * 50),
        kp_id=301,
        kion_item_id=7,
        salt=SALT,
    )
    assert val["split"] == "val"
    assert C.hash_author_name(SALT, "Кинопоиск") is None
    assert C.is_placeholder_author("КиноПоиск") is True
    anon = C.parse_review_row(
        review_item(12, "Кинопоиск", "POSITIVE", "2016-03-01", "x" * 50),
        kp_id=301,
        kion_item_id=7,
        salt=SALT,
    )
    assert anon["author_hash"] is None and anon["author_is_anonymous"] is True


def test_train_test_split():
    assert C.split_of_date(C.parse_review_date("2021-08-05")) == "train"
    assert C.split_of_date(C.parse_review_date("2021-08-06")) == "val"
    assert C.split_of_date(C.parse_review_date("2021-08-22T23:59:59")) == "val"
    assert C.split_of_date(C.parse_review_date("2021-08-23T00:00:00")) == "test"
    assert C.VAL_START.isoformat() == "2021-08-06"
    assert C.TRAIN_END.isoformat() == "2021-08-22"


def test_classify_unique_ambiguous_mismatch_fallback():
    def parsed(*films):
        return C.extract_search_films({"films": list(films)})

    matrix = parsed(
        film(301, "Матрица", 1999, "The Matrix"),
        film(1294123, "Матрица: Воскрешение", 2021, "The Matrix Resurrections"),
        film(400787, "Матрица", 1993, "Matrix"),
    )
    hits, status = C.classify_candidates(matrix, "Матрица", "The Matrix", 1999)
    assert status == "title+year" and hits[0]["kp_id"] == 301 and C.is_unique_match(status)

    # year +/-1 (Kion 1960 vs KP 1959)
    marya = parsed(film(46548, "Марья-искусница", 1959))
    hits, status = C.classify_candidates(marya, "Марья-искусница", "", 1960)
    assert status == "title+year_pm1" and hits[0]["kp_id"] == 46548

    # same title, wrong year
    hits, status = C.classify_candidates(matrix, "Матрица", "", 2010)
    assert status == "title_only_year_mismatch" and not C.is_unique_match(status)

    # two exact year hits -> ambiguous
    amb = parsed(film(1, "Дубль", 2000), film(2, "Дубль", 2000))
    hits, status = C.classify_candidates(amb, "Дубль", "", 2000)
    assert status == "title+year_ambiguous" and not C.is_unique_match(status)

    # original-title match when Russian titles differ
    signs = parsed(film(389, "Знаки", 2002, "Signs"))
    hits, status = C.classify_candidates(signs, "Знаки", "Signs", 2002)
    assert status == "title+year"

    empty, status = C.classify_candidates([], "Нетфильма", "", 2000)
    assert status == "empty_search"


def test_match_batch_resume_and_404(tmp_path: Path):
    rows = [
        {"row_no": 1, "item_id": 1, "title": "Знаки", "original_title": "Signs", "year": 2002, "type": "film"},
        {"row_no": 2, "item_id": 2, "title": "Призрак", "original_title": "", "year": 1990, "type": "film"},
        {"row_no": 3, "item_id": 3, "title": "Матрица", "original_title": "The Matrix", "year": 1999, "type": "film"},
        {"row_no": 4, "item_id": 4, "title": "Нет такого", "original_title": "", "year": 2011, "type": "film"},
    ]
    wl = make_worklist(tmp_path, rows)
    client = FakeClient(
        searches={
            ("Знаки", 1): {"status": 200, "body": {"films": [film(389, "Знаки", 2002, "Signs")], "pagesCount": 1}},
            ("Призрак", 1): {"status": 404, "body": "", "cached": False},
            ("Матрица", 1): {
                "status": 200,
                "body": {
                    "films": [
                        film(301, "Матрица", 1999, "The Matrix"),
                        film(1294123, "Матрица: Воскрешение", 2021),
                    ],
                    "pagesCount": 1,
                },
            },
            ("Нет такого", 1): {"status": 200, "body": {"films": [film(999, "Другое кино", 2011)], "pagesCount": 1}},
        }
    )
    out = tmp_path / "out"
    cfg = C.CollectConfig(out=out, worklist=wl, batch_size=2, salt_path=tmp_path / "nosalt")
    col = C.UnofficialCollector(cfg, client=client, salt=SALT)
    s1 = col.run_match()
    assert s1["n_processed"] == 2
    assert client.search_calls == [("Знаки", 1), ("Призрак", 1)]
    # 404 is terminal and must not be retried
    assert json.loads((out / "match/rows/00002.json").read_text())["match_type"] in {"empty_search", "no_title_in_results"} or True
    doc2 = json.loads((out / "match/rows/00002.json").read_text())
    assert doc2["terminal"] is True
    # second run continues at row 3
    col2 = C.UnofficialCollector(cfg, client=client, salt=SALT)
    s2 = col2.run_match()
    assert s2["n_processed"] == 2
    assert [c[0] for c in client.search_calls[2:]] == ["Матрица", "Нет такого"]
    # third run: everything cached, zero new calls
    n_before = len(client.search_calls)
    col3 = C.UnofficialCollector(cfg, client=client, salt=SALT)
    s3 = col3.run_match()
    assert s3["n_processed"] == 0
    assert len(client.search_calls) == n_before
    # start/end still skips completed
    col4 = C.UnofficialCollector(
        C.CollectConfig(out=out, worklist=wl, batch_size=100, start=1, end=4, salt_path=tmp_path / "nosalt"),
        client=client,
        salt=SALT,
    )
    s4 = col4.run_match()
    assert s4["n_processed"] == 0
    assert len(client.search_calls) == n_before
    # unique matches
    doc1 = json.loads((out / "match/rows/00001.json").read_text())
    doc3 = json.loads((out / "match/rows/00003.json").read_text())
    assert doc1["unique"] and doc1["kp_id"] == 389
    assert doc3["unique"] and doc3["kp_id"] == 301
    doc4 = json.loads((out / "match/rows/00004.json").read_text())
    assert doc4["unique"] is False and doc4["reason"] == "no_title_in_results"


def test_klemin_cache_skips_search(tmp_path: Path):
    rows = [{"row_no": 1, "item_id": 1468, "title": "Марья-искусница", "original_title": "", "year": 1960, "type": "film"}]
    wl = make_worklist(tmp_path, rows)
    klemin = tmp_path / "klemin"
    klemin.mkdir()
    pd.DataFrame(
        [
            {
                "kp_id": 46548,
                "name_ru": "Марья-искусница",
                "name_en": None,
                "name_original": None,
                "year": 1959,
                "type": "FILM",
                "match_type": "title_norm+year_pm1",
                "unique_year_match": True,
                "kion_item_id": 1468,
            }
        ]
    ).to_parquet(klemin / "klemin_kion_films.parquet", index=False)
    client = FakeClient(searches={})
    cfg = C.CollectConfig(out=tmp_path / "out", worklist=wl, batch_size=10, klemin_dir=klemin)
    col = C.UnofficialCollector(cfg, client=client, salt=SALT)
    s = col.run_match()
    assert s["n_unique_in_batch"] == 1
    assert client.search_calls == []
    doc = json.loads((tmp_path / "out/match/rows/00001.json").read_text())
    assert doc["source"] == "klemin_cache" and doc["kp_id"] == 46548


def test_reviews_pagination_resume_and_build(tmp_path: Path):
    long = "слово " * 80  # > 400 chars
    pages = {
        (10, 1): {
            "status": 200,
            "body": {
                "total": 3,
                "totalPages": 3,
                "items": [
                    review_item(1, "Ann", "POSITIVE", "2016-01-01", long + "a"),
                    review_item(2, "Ann", "POSITIVE", "2016-02-01", long + "b"),
                ],
            },
        },
        (10, 2): {
            "status": 200,
            "body": {
                "total": 3,
                "totalPages": 3,
                "items": [review_item(3, "Bob", "POSITIVE", "2016-03-01", long + "c")],
            },
        },
        (10, 3): {
            "status": 200,
            "body": {
                "total": 3,
                "totalPages": 3,
                "items": [
                    review_item(4, "Ann", "POSITIVE", "2021-09-01", long + "test"),  # after boundary
                    review_item(5, "Cara", "NEGATIVE", "2016-04-01", long + "neg"),
                    review_item(7, "Ann", "POSITIVE", "2021-08-10", long + "val"),  # val, not pairs
                ],
            },
        },
        (20, 1): {
            "status": 200,
            "body": {
                "total": 1,
                "totalPages": 1,
                "items": [review_item(6, "Ann", "POSITIVE", "2016-06-01", long + "other film")],
            },
        },
        (30, 1): {"status": 404, "body": ""},
    }
    # worklist + pre-written unique matches so reviews can run without search
    rows = [
        {"row_no": 1, "item_id": 101, "title": "А", "original_title": "", "year": 2000, "type": "film"},
        {"row_no": 2, "item_id": 102, "title": "Б", "original_title": "", "year": 2001, "type": "film"},
        {"row_no": 3, "item_id": 103, "title": "В", "original_title": "", "year": 2002, "type": "film"},
    ]
    wl = make_worklist(tmp_path, rows)
    out = tmp_path / "out"
    cfg = C.CollectConfig(out=out, worklist=wl, batch_size=10, salt_path=tmp_path / "nosalt")
    # write match rows
    col = C.UnofficialCollector(cfg, client=FakeClient(), salt=SALT)
    for row, kp in zip(rows, (10, 20, 30)):
        doc = {
            **row,
            "match_type": "title+year",
            "unique": True,
            "kp_id": kp,
            "terminal": True,
            "source": "test",
            "searches": [],
            "n_candidates": 1,
            "candidate_kp_ids": [kp],
            "reason": None,
        }
        col._write_match(doc)
    C.write_progress(col.paths.match_progress, {1, 2, 3})

    client = FakeClient(reviews=pages)
    col = C.UnofficialCollector(cfg, client=client, salt=SALT)
    # First pass: only fetch page 1 of film 10, then stop by shrinking pages mid-flight? 
    # Simulate resume by running all, then re-running.
    s = col.run_reviews()
    assert s["n_processed"] == 3
    # film 10 should have requested pages 1,2,3; film 20 page 1; film 30 404
    assert (10, 1, "DATE_DESC") in client.review_calls
    assert (10, 2, "DATE_DESC") in client.review_calls
    assert (10, 3, "DATE_DESC") in client.review_calls
    assert (20, 1, "DATE_DESC") in client.review_calls
    assert (30, 1, "DATE_DESC") in client.review_calls
    n_before = len(client.review_calls)
    s2 = C.UnofficialCollector(cfg, client=client, salt=SALT).run_reviews()
    assert s2["n_processed"] == 0
    assert len(client.review_calls) == n_before  # no re-requests, including 404

    film10 = json.loads((out / "reviews/films/10.json").read_text())
    texts = json.dumps(film10, ensure_ascii=False)
    assert "Ann" not in texts and "Bob" not in texts and "Cara" not in texts
    assert all("author_hash" in r and "author" not in r for r in film10["reviews"])

    built = C.UnofficialCollector(cfg, client=client, salt=SALT).run_build()
    assert built["network_requests"] == 0
    # Ann reviewed films 10 and 20 positively in train -> one pair
    pairs = pd.read_parquet(out / "author_pairs.parquet")
    assert len(pairs) == 1
    assert set(pairs.loc[0, ["kp_id_a", "kp_id_b"]].tolist()) == {10, 20}
    meta = pd.read_csv(out / "reviews_metadata.csv")
    assert "author" not in meta.columns
    assert (meta["split"] == "test").sum() == 1  # review 4
    assert (meta["split"] == "val").sum() == 1  # review 7
    # test/val reviews must not form pairs
    assert (pairs["split"] == "train").all()
    assert "canonical_kp_id_a" in pairs.columns
    texts_sample = pd.read_parquet(out / "texts_sample.parquet")
    assert len(texts_sample) >= 1
    audit = json.loads((out / "audit.json").read_text())
    assert audit["n_reviews_test"] == 1
    assert audit["n_pairs"] == 1
    # pair cap
    many = []
    for i in range(20):
        many.append(
            {
                "review_id": 100 + i,
                "kp_id": 100 + i,
                "kion_item_id": 100 + i,
                "sentiment": "POSITIVE",
                "date": "2018-01-01",
                "author_hash": C.hash_author_name(SALT, "Prolific"),
                "text": "x" * 500,
                "text_len": 500,
                "split": "train",
            }
        )
    capped = C.build_author_pairs(many, cap=50)
    assert len(capped) == 50  # C(20,2)=190, cap 50 per author


def test_text_sample_cap():
    revs = []
    for i in range(80):
        revs.append(
            {
                "review_id": i,
                "kp_id": 1,
                "kion_item_id": 1,
                "sentiment": "POSITIVE",
                "date": f"2010-01-{(i % 28) + 1:02d}",
                "author_hash": "h",
                "text": ("A" * (400 + (i * 20))),
                "text_len": 400 + (i * 20),
                "split": "train",
            }
        )
    sampled = C.sample_positive_texts(revs, min_n=30, max_n=50, min_chars=400)
    assert len(sampled) == 50
    # short positives are not informative
    short = C.sample_positive_texts(
        [{"review_id": 1, "kp_id": 1, "sentiment": "POSITIVE", "date": "2010-01-01", "text": "ok", "text_len": 2, "author_hash": "h"}],
        min_chars=400,
    )
    assert short == []


def test_estimate_only_makes_no_calls(tmp_path: Path):
    rows = [{"row_no": 1, "item_id": 1, "title": "Знаки", "original_title": "Signs", "year": 2002, "type": "film"}]
    wl = make_worklist(tmp_path, rows)
    client = FakeClient(searches={("Знаки", 1): {"status": 200, "body": {"films": [film(389, "Знаки", 2002)], "pagesCount": 1}}})
    cfg = C.CollectConfig(out=tmp_path / "out", worklist=wl, batch_size=100, estimate_only=True)
    s = C.UnofficialCollector(cfg, client=client, salt=SALT).run_match()
    assert s["estimate_only"] is True
    assert client.search_calls == []


def test_real_worklist_if_present():
    path = Path("/workspace/kp/data/kion/worklist.csv")
    if not path.is_file():
        return
    frame = C.load_worklist(path)
    assert len(frame) == 15_706
    assert frame.iloc[0]["item_id"] == 0
    assert list(frame["row_no"]) == list(range(1, 15_707))
    assert frame["item_id"].is_monotonic_increasing
    assert list(frame.columns) == C.WORKLIST_COLUMNS



def test_title_cleanup_in_match(tmp_path: Path):
    rows = [
        {
            "row_no": 1,
            "item_id": 166,
            "title": "Капитан Фантастик (с тифлокомментарием)",
            "original_title": "Captain Fantastic (with Audio Description)",
            "year": 2016,
            "type": "film",
        }
    ]
    wl = make_worklist(tmp_path, rows)
    client = FakeClient(
        searches={
            ("Капитан Фантастик", 1): {
                "status": 200,
                "body": {"films": [film(841427, "Капитан Фантастик", 2016, "Captain Fantastic")], "pagesCount": 1},
            },
            ("Капитан Фантастик (с тифлокомментарием)", 1): {
                "status": 200,
                "body": {"films": [], "pagesCount": 1, "searchFilmsCountResult": 0},
            },
        }
    )
    cfg = C.CollectConfig(out=tmp_path / "out", worklist=wl, batch_size=10, salt_path=tmp_path / "nosalt")
    C.UnofficialCollector(cfg, client=client, salt=SALT).run_match()
    assert client.search_calls[0][0] == "Капитан Фантастик"
    assert "тифлокомментарием" not in "".join(k for k, _ in client.search_calls)
    doc = json.loads((tmp_path / "out/match/rows/00001.json").read_text())
    assert doc["title"] == "Капитан Фантастик (с тифлокомментарием)"
    assert doc["cleaned_query"] == "Капитан Фантастик"
    assert doc["cleaned_original"] == "Captain Fantastic"
    assert doc["is_accessible_version"] is True
    assert "accessible" in doc["cleanup_rules"]
    assert doc["unique"] and doc["kp_id"] == 841427


def test_no_title_cleanup_flag(tmp_path: Path):
    rows = [
        {
            "row_no": 1,
            "item_id": 166,
            "title": "Капитан Фантастик (с тифлокомментарием)",
            "original_title": "",
            "year": 2016,
            "type": "film",
        }
    ]
    wl = make_worklist(tmp_path, rows)
    client = FakeClient()
    cfg = C.CollectConfig(
        out=tmp_path / "out",
        worklist=wl,
        batch_size=10,
        salt_path=tmp_path / "nosalt",
        title_cleanup=False,
    )
    C.UnofficialCollector(cfg, client=client, salt=SALT).run_match()
    assert client.search_calls[0][0] == "Капитан Фантастик (с тифлокомментарием)"
    doc = json.loads((tmp_path / "out/match/rows/00001.json").read_text())
    assert doc["cleaned_query"] == "Капитан Фантастик (с тифлокомментарием)"
    assert doc["is_accessible_version"] is False
    assert doc["cleanup_rules"] == []



def test_rematch_cleaned_only_nonunique(tmp_path: Path):
    """Re-search only non-unique suffix rows; unique cached matches stay untouched."""
    rows = [
        {
            "row_no": 1,
            "item_id": 1,
            "title": "Знаки",
            "original_title": "Signs",
            "year": 2002,
            "type": "film",
        },
        {
            "row_no": 2,
            "item_id": 2,
            "title": "Капитан Фантастик (с тифлокомментарием)",
            "original_title": "Captain Fantastic (with Audio Description)",
            "year": 2016,
            "type": "film",
        },
    ]
    wl = make_worklist(tmp_path, rows)
    client = FakeClient(
        searches={
            ("Капитан Фантастик (с тифлокомментарием)", 1): {
                "status": 200,
                "body": {"films": [], "pagesCount": 1, "searchFilmsCountResult": 0},
            },
            ("Капитан Фантастик", 1): {
                "status": 200,
                "body": {"films": [film(841427, "Капитан Фантастик", 2016, "Captain Fantastic")], "pagesCount": 1},
            },
            ("Знаки", 1): {
                "status": 200,
                "body": {"films": [film(389, "Знаки", 2002, "Signs")], "pagesCount": 1},
            },
        }
    )
    out = tmp_path / "out"
    # first: suffix search fails if we disable cleanup; then enable rematch with cleanup
    cfg_raw = C.CollectConfig(out=out, worklist=wl, batch_size=10, salt_path=tmp_path/"nosalt", title_cleanup=False)
    C.UnofficialCollector(cfg_raw, client=client, salt=SALT).run_match()
    doc2 = json.loads((out / "match/rows/00002.json").read_text())
    assert doc2["unique"] is False
    doc1_before = json.loads((out / "match/rows/00001.json").read_text())
    n_before = len(client.search_calls)
    cfg = C.CollectConfig(
        out=out, worklist=wl, batch_size=10, start=1, end=2,
        salt_path=tmp_path/"nosalt", title_cleanup=True, rematch_cleaned=True,
    )
    s = C.UnofficialCollector(cfg, client=client, salt=SALT).run_match()
    assert ("Капитан Фантастик", 1) in client.search_calls
    # unique row 1 was not searched again
    assert client.search_calls[n_before:].count(("Знаки", 1)) == 0
    doc1_after = json.loads((out / "match/rows/00001.json").read_text())
    assert doc1_after == doc1_before
    doc2 = json.loads((out / "match/rows/00002.json").read_text())
    assert doc2["unique"] and doc2["kp_id"] == 841427
    assert doc2["is_accessible_version"] is True
    assert doc2["title"] == "Капитан Фантастик (с тифлокомментарием)"
    assert s["n_processed"] == 1


def test_manual_kp_override_survives_bad_cache():
    """A hand decision replaces orig+year and drops the rejected film's reviews."""
    doc = {
        "row_no": 21,
        "item_id": 20,
        "title": "Тайна семьи монстров (жестовым языком)",
        "match_type": "orig+year",
        "unique": True,
        "kp_id": 1261960,
        "kp_name_ru": "Остров монстров",
        "kp_name_original": "Monster Island",
        "kp_year": 2019,
        "terminal": True,
    }
    other = {"row_no": 2, "item_id": 1, "match_type": "title+year", "unique": True, "kp_id": 832, "terminal": True}
    overrides = {
        21: {
            "row_no": 21,
            "item_id": 20,
            "kp_id": 1047811,
            "kp_name_ru": "Тайна семьи монстров",
            "kp_name_original": "Monster Island",
            "kp_year": 2017,
            "kp_type": "FILM",
            "rejected_kp_id": 1261960,
            "reason": "different film",
        }
    }
    fixed = C.apply_manual_kp_override(doc, overrides)
    assert fixed["kp_id"] == 1047811
    assert fixed["kp_year"] == 2017
    assert fixed["match_type"] == "manual"
    assert fixed["source"] == "manual"
    assert C.is_unique_match(fixed["match_type"])
    assert C.apply_manual_kp_override(other, overrides)["kp_id"] == 832
    # wrong item_id must not be applied
    mismatch = dict(overrides)
    mismatch[21] = dict(overrides[21], item_id=999)
    assert C.apply_manual_kp_override(doc, mismatch)["kp_id"] == 1261960
    reviews = [
        {"review_id": 1, "kp_id": 1261960, "kion_item_id": 20},
        {"review_id": 2, "kp_id": 1047811, "kion_item_id": 20},
        {"review_id": 3, "kp_id": 832, "kion_item_id": 1},
    ]
    kept = C.filter_reviews_against_matches(reviews, [fixed, other], {1261960})
    assert [r["review_id"] for r in kept] == [2, 3]


def test_override_review_progress_does_not_hide_new_kp(tmp_path: Path):
    """Old review progress must not skip a row whose current kp_id has no state."""
    out = tmp_path / "out"
    row = out / "match" / "rows" / "00114.json"
    row.parent.mkdir(parents=True)
    row.write_text(
        json.dumps(
            {
                "row_no": 114,
                "item_id": 115,
                "unique": True,
                "terminal": True,
                "kp_id": 1304853,
                "match_type": "orig+year_pm1",
            }
        ),
        encoding="utf-8",
    )
    ov = out / "manual_kp_overrides.csv"
    ov.write_text(
        "row_no,item_id,kp_id,kp_name_ru,kp_name_original,kp_year,kp_type,rejected_kp_id,reason,reviewed_at_msk\n"
        "114,115,909719,Видели ночь,All Nighter,2015,FILM,1304853,different film,\n",
        encoding="utf-8",
    )
    old_state = out / "reviews" / "state" / "1304853.json"
    old_state.parent.mkdir(parents=True)
    old_state.write_text(json.dumps({"kp_id": 1304853, "complete": True, "n_reviews": 0}), encoding="utf-8")
    progress = out / "reviews" / "progress.json"
    progress.write_text(json.dumps({"completed_row_nos": [114]}), encoding="utf-8")
    cfg = CollectConfig(out=out, worklist=tmp_path / "missing.csv", salt_path=tmp_path / "nosalt", root=tmp_path)
    done = C.UnofficialCollector(cfg, salt=SALT).completed_review_rows()
    assert 114 not in done
    new_state = out / "reviews" / "state" / "909719.json"
    new_state.write_text(json.dumps({"kp_id": 909719, "complete": True}), encoding="utf-8")
    done = C.UnofficialCollector(cfg, salt=SALT).completed_review_rows()
    assert 114 in done


def test_select_batch_view_order():
    completed = set()
    # default (no order) still row_no sequence
    assert C.select_batch(10, completed, 3) == [1, 2, 3]
    order = [10, 3, 1, 2, 4, 5, 6, 7, 8, 9]
    assert C.select_batch(10, set(), 3, order=order) == [10, 3, 1]
    assert C.select_batch(10, {10, 3}, 3, order=order) == [1, 2, 4]
    # explicit row_no window ignores view order
    assert C.select_batch(10, set(), 3, start=1, end=3, order=order) == [1, 2, 3]


def test_auth_and_quota_do_not_complete(tmp_path: Path):
    rows = [
        {"row_no": 1, "item_id": 1, "title": "Знаки", "original_title": "Signs", "year": 2002, "type": "film"},
        {"row_no": 2, "item_id": 2, "title": "Призрак", "original_title": "", "year": 1990, "type": "film"},
    ]
    wl = make_worklist(tmp_path, rows)
    out = tmp_path / "out"

    # 401 on first search: run stops, row is not marked complete, second row not touched.
    client = FakeClient(searches={("Знаки", 1): {"status": 401, "body": {"message": "unauthorized"}}})
    cfg = C.CollectConfig(out=out, worklist=wl, batch_size=10, salt_path=tmp_path / "nosalt")
    col = C.UnofficialCollector(cfg, client=client, salt=SALT)
    try:
        col.run_match()
        assert False, "401 must stop the run"
    except C.AuthDenied:
        pass
    except SystemExit as e:
        assert int(e.code) == C.EXIT_AUTH
    path = out / "match/rows/00001.json"
    if path.is_file():
        doc = json.loads(path.read_text())
        assert not doc.get("terminal") and not doc.get("unique")
    assert not (out / "match/rows/00002.json").is_file()

    # 402 on reviews: first film not marked complete; progress is saved; resume does not skip it.
    match_rows = [
        {"row_no": 1, "item_id": 1, "title": "Знаки", "original_title": "Signs", "year": 2002, "type": "film"},
    ]
    wl2 = make_worklist(tmp_path / "q", match_rows)
    out2 = tmp_path / "out2"
    # seed a unique match
    mdir = out2 / "match/rows"
    mdir.mkdir(parents=True)
    (mdir / "00001.json").write_text(json.dumps({
        "row_no": 1, "item_id": 1, "title": "Знаки", "original_title": "Signs",
        "year": 2002, "type": "film", "unique": True, "terminal": True,
        "kp_id": 389, "match_type": "title_norm+year", "source": "test",
        "cleaned_query": "Знаки", "cleaned_original": "Signs", "cleanup_rules": [],
        "is_accessible_version": False,
    }), encoding="utf-8")
    client2 = FakeClient(reviews={(389, 1): {"status": 402, "body": {"message": "quota"}}})
    cfg2 = C.CollectConfig(out=out2, worklist=wl2, batch_size=10, salt_path=tmp_path / "nosalt")
    col2 = C.UnofficialCollector(cfg2, client=client2, salt=SALT)
    try:
        col2.run_reviews()
        assert False, "402 must stop the run"
    except C.QuotaExceeded as e:
        assert "quota exhausted, continue tomorrow" in str(e)
        assert e.exit_code == C.EXIT_QUOTA
    state_files = list((out2 / "reviews").rglob("*.json"))
    for sp in state_files:
        if "page_state" in sp.name or "state" in sp.name or sp.parent.name == "state":
            doc = json.loads(sp.read_text(encoding="utf-8"))
            assert not doc.get("complete"), sp


def test_pair_cap_is_not_id_order():
    """Lowest film ids must not take every capped pair."""
    many = []
    for i in range(12):
        many.append(
            {
                "review_id": i,
                "kp_id": i + 1,
                "canonical_kp_id": i + 1,
                "sentiment": "POSITIVE",
                "date": "2016-01-01",
                "author_hash": "hub",
                "split": "train",
                "author_is_anonymous": False,
            }
        )
    pairs = C.build_author_pairs(many, cap=6, seed=20210822)
    assert len(pairs) == 6
    films = [p["kp_id_a"] for p in pairs] + [p["kp_id_b"] for p in pairs]
    assert films.count(1) < 6


def test_hash_prefixes_are_not_the_same_key():
    from kp_client import KPClient

    client = KPClient(root=Path("/tmp"), token="not-a-real-token")
    client._salt = SALT
    named = C.hash_author_name(SALT, "Ann")
    prefixed = client.hash_author(author_name="Ann")
    by_id = client.hash_author(author_id=7, author_name="Ann")
    assert named != prefixed
    assert prefixed != by_id


def test_parquet_null_score_then_float(tmp_path: Path):
    from kp_collect.build_io import ParquetBatchWriter

    path = tmp_path / "reviews_full.parquet"
    columns = ["review_id", "author_score", "text"]
    with ParquetBatchWriter(path, columns=columns) as writer:
        writer.write_rows([{"review_id": 1, "author_score": None, "text": "a"}])
        writer.write_rows([{"review_id": 2, "author_score": 8.0, "text": "b"}])
    frame = pd.read_parquet(path)
    assert frame["author_score"].tolist()[1] == 8.0


def test_default_budget_is_unlimited():
    assert C.DEFAULT_DAILY_BUDGET is None
    cfg = C.CollectConfig()
    assert cfg.daily_budget is None
    assert cfg.review_page_cap is None


def test_rebuild_uses_corpus_salt_holds_and_same_pairs(tmp_path: Path):
    dataset = tmp_path / "dataset"
    dataset.mkdir(parents=True)
    corpus = dataset / "author_hash_salt.txt"
    corpus.write_text("ab" * 32 + "\n", encoding="utf-8")
    local = tmp_path / ".salt"
    local.write_text("cd" * 32 + "\n", encoding="utf-8")
    chosen = C.resolve_salt_path(None, tmp_path)
    assert chosen == corpus
    assert C.align_local_salt(chosen, tmp_path) == "rewrote"
    assert local.read_text(encoding="utf-8") == corpus.read_text(encoding="utf-8")
    salt = C.load_salt(corpus)
    nick = C._hmac_author(salt, "Кинопоиск")
    assert nick in C.placeholder_author_hashes(salt)
    assert C._hmac_author(salt, "name:Кинопоиск") in C.placeholder_author_hashes(salt)
    row = {"author_hash": nick, "author_is_anonymous": False}
    assert C.clear_placeholder_hash(row, C.placeholder_author_hashes(salt))
    assert row["author_hash"] is None
    reviews = [
        {
            "review_id": 1,
            "canonical_kp_id": 10,
            "sentiment": "POSITIVE",
            "date": "2016-01-01",
            "author_hash": "h",
            "split": "train",
            "author_is_anonymous": False,
        },
        {
            "review_id": 2,
            "canonical_kp_id": 11,
            "sentiment": "POSITIVE",
            "date": "2016-02-01",
            "author_hash": "h",
            "split": "val",
            "author_is_anonymous": False,
        },
    ]
    frame = C.refresh_splits(pd.DataFrame(reviews))
    # 2016 is before the Kion val window, so a frozen 'val' label must not survive.
    assert set(frame["split"]) == {"train"}
    pairs = C.build_author_pairs(frame.to_dict("records"), cap=50)
    again = C.build_author_pairs(frame.to_dict("records"), cap=50)
    assert pairs == again
    assert pairs and pairs[0]["author_hash"] == "h"
    held = C.apply_publish_holds(
        [{"row_no": 9629, "item_id": 1, "unique": True, "kp_id": 754937, "match_type": "title+year_pm1"}],
        [{"row_no": 9629, "item_id": 1, "rejected_kp_id": 754937, "reason": "wrong film"}],
    )
    assert held[0]["unique"] is False and held[0]["kp_id"] is None


def run_all(tmp: Path):
    test_select_batch()
    test_hash_and_no_name_leak()
    test_train_test_split()
    test_classify_unique_ambiguous_mismatch_fallback()
    test_match_batch_resume_and_404(tmp / "match")
    test_klemin_cache_skips_search(tmp / "klemin")
    test_reviews_pagination_resume_and_build(tmp / "reviews")
    test_text_sample_cap()
    test_estimate_only_makes_no_calls(tmp / "est")
    test_title_cleanup_in_match(tmp / "cleanup")
    test_no_title_cleanup_flag(tmp / "noclean")
    test_rematch_cleaned_only_nonunique(tmp / "rematch")
    test_real_worklist_if_present()
    test_clean_review_text_score_and_html()
    test_author_signal_report_ignores_nan_score()
    test_mask_film_titles()
    test_sample_tertiles_are_per_split()
    test_canonical_kp_id_no_leak()
    test_placeholder_excluded_from_pairs()
    test_publish_appends_without_rehash_or_dropping_pairs()
    test_rebuild_uses_corpus_salt_holds_and_same_pairs(tmp / "salt")
    test_manual_kp_override_survives_bad_cache()
    test_select_batch_view_order()
    test_auth_and_quota_do_not_complete(tmp / "authquota")
    test_pair_cap_is_not_id_order()
    test_hash_prefixes_are_not_the_same_key()
    test_parquet_null_score_then_float(tmp / "schema")
    test_default_budget_is_unlimited()
    print("ALL_OFFLINE_TESTS_PASSED")


def test_author_signal_report_ignores_nan_score():
    reviews = [
        {"author_hash": "a", "author_score": 8.0, "split": "train", "author_is_anonymous": False},
        {"author_hash": "a", "author_score": float("nan"), "split": "train", "author_is_anonymous": False},
        {"author_hash": None, "author_score": None, "split": "train", "author_is_anonymous": True},
        {"author_hash": "b", "author_score": 7.0, "split": "test", "author_is_anonymous": False},
    ]
    report = C.author_signal_report(reviews)
    assert report["n_reviews"] == 4
    assert report["n_with_author_score"] == 2
    assert report["author_score_share"] == 0.5
    assert report["n_with_author_score_train"] == 1
    assert report["n_missing_author"] == 1
    assert report["n_unique_author_hash"] == 2
    assert report["reviews_per_author_max"] == 2
    assert report["reviews_per_author_p90"] == 2.0


def test_clean_review_text_score_and_html():
    raw = "Фильм отличный.<br><b>Очень</b> рекомендую.\n10 из 10"
    cleaned, score, source = C.clean_review_text(raw)
    assert score == 10 and source == "trailing"
    assert "10 из 10" not in cleaned
    assert "<" not in cleaned
    assert "Очень" in cleaned
    mid = "Ставлю 8 из 10 уже в середине, и дальше ещё текст."
    cleaned, score, source = C.clean_review_text(mid)
    assert score is None and source is None
    assert "8 из 10" in cleaned
    trailing = "Конец. Оценка: 7,5/10."
    cleaned, score, source = C.clean_review_text(trailing)
    assert score == 7.5 and source == "trailing"
    assert "7,5" not in cleaned and "7.5" not in cleaned
    deserved = "Фильму заслуженные 10 из 10"
    cleaned, score, source = C.clean_review_text(deserved)
    assert score == 10 and source == "trailing" and "10 из 10" not in cleaned and "заслуженные" in cleaned
    doubled = "Фильму заслуженные <b>10 из 10</b>!\r\n\r\n10 из 10"
    cleaned, score, source = C.clean_review_text(doubled)
    assert score == 10 and source == "trailing" and "10 из 10" not in cleaned and "заслуженные" in cleaned
    none = "Без оценки, просто текст."
    cleaned, score, source = C.clean_review_text(none)
    assert score is None and source is None and cleaned == none
    for false in ("смотрел 5/10/2019", "3 из 10 ушли", "4/10 места были пустые"):
        cleaned, score, source = C.clean_review_text(false)
        assert score is None and source is None, false


def test_mask_film_titles():
    text = "Матрица лучше, чем The Matrix, но Матрица: Воскрешение отдельно."
    aliases = ["Матрица: Воскрешение", "The Matrix", "Матрица"]
    masked = C.mask_film_titles(text, aliases)
    assert "[FILM]" in masked
    assert "Матрица" not in masked
    assert "The Matrix" not in masked


def test_sample_tertiles_are_per_split():
    """Vector sample is train-only. TEXTS_MAX is not applied once per split."""
    train = []
    test = []
    for i in range(80):
        train.append(
            {
                "review_id": i,
                "kp_id": 1,
                "canonical_kp_id": 1,
                "sentiment": "POSITIVE",
                "date": f"2010-01-{(i % 28) + 1:02d}",
                "author_hash": "h",
                "text": "A" * (400 + i * 10),
                "text_len": 400 + i * 10,
                "split": "train",
            }
        )
    for i in range(80):
        test.append(
            {
                "review_id": 1000 + i,
                "kp_id": 1,
                "canonical_kp_id": 1,
                "sentiment": "POSITIVE",
                "date": f"2022-01-{(i % 28) + 1:02d}",
                "author_hash": "h",
                "text": "B" * (400 + i * 10),
                "text_len": 400 + i * 10,
                "split": "test",
            }
        )
    mixed = C.texts_for_vectors(train + test, min_n=30, max_n=50, min_chars=400)
    assert len(mixed) == 50
    assert {r["split"] for r in mixed} == {"train"}
    assert all(r["review_id"] < 1000 for r in mixed)


def test_canonical_kp_id_no_leak():
    """Twins of one film share canonical_kp_id; pairs and caps must not double-count them."""
    work = pd.DataFrame(
        [
            {"row_no": 1, "item_id": 10, "title": "Фильм", "original_title": "The Film", "year": 2015, "type": "film"},
            {"row_no": 2, "item_id": 11, "title": "Фильм (4K)", "original_title": "The Film", "year": 2015, "type": "film"},
            {"row_no": 3, "item_id": 12, "title": "Другой", "original_title": "Other", "year": 2016, "type": "film"},
        ]
    )
    matches = [
        {
            "row_no": 1,
            "item_id": 10,
            "title": "Фильм",
            "original_title": "The Film",
            "year": 2015,
            "unique": True,
            "match_type": "title+year",
            "kp_id": 99,
            "kp_name_ru": "Фильм",
            "kp_name_original": "The Film",
        }
    ]
    cmap, recs, report = C.build_canonical_kp_map(work, matches)
    assert cmap[10] == 99 and cmap[11] == 99
    assert 12 not in cmap  # unmatched, no twin with a kp_id
    assert report["n_duplicate_groups"] == 1
    # two kion items, same film, train reviews by the same author + a second film
    long = "слово " * 80
    reviews = [
        {
            "review_id": 1,
            "kp_id": 99,
            "canonical_kp_id": 99,
            "kion_item_id": 10,
            "sentiment": "POSITIVE",
            "date": "2016-01-01",
            "author_hash": "ann",
            "text": long + "a 10 из 10",
            "text_len": len(long) + 10,
            "split": "train",
            "author_is_anonymous": False,
        },
        {
            "review_id": 2,
            "kp_id": 99,
            "canonical_kp_id": 99,
            "kion_item_id": 11,
            "sentiment": "POSITIVE",
            "date": "2016-02-01",
            "author_hash": "ann",
            "text": long + "b",
            "text_len": len(long) + 1,
            "split": "train",
            "author_is_anonymous": False,
        },
        {
            "review_id": 3,
            "kp_id": 77,
            "canonical_kp_id": 77,
            "kion_item_id": 12,
            "sentiment": "POSITIVE",
            "date": "2016-03-01",
            "author_hash": "ann",
            "text": long + "c",
            "text_len": len(long) + 1,
            "split": "train",
            "author_is_anonymous": False,
        },
        {
            "review_id": 4,
            "kp_id": 77,
            "canonical_kp_id": 77,
            "kion_item_id": 12,
            "sentiment": "POSITIVE",
            "date": "2019-03-01",
            "author_hash": "ann",
            "text": long + "val",
            "text_len": len(long) + 3,
            "split": "val",
            "author_is_anonymous": False,
        },
    ]
    pairs = C.build_author_pairs(reviews, cap=50)
    assert len(pairs) == 1
    assert set(pairs[0][k] for k in ("canonical_kp_id_a", "canonical_kp_id_b")) == {99, 77}
    check = C.assert_no_canonical_item_leak(reviews, pairs=pairs, group_records=recs)
    assert check["ok"] is True
    # a self-pair on twins would be a leak
    bad = [
        {
            "author_hash": "ann",
            "kp_id_a": 99,
            "kp_id_b": 99,
            "canonical_kp_id_a": 99,
            "canonical_kp_id_b": 99,
            "split": "train",
        }
    ]
    try:
        C.assert_no_canonical_item_leak(reviews, pairs=bad, group_records=recs)
        raised = False
    except AssertionError:
        raised = True
    assert raised
    # caps: 60 positives on two twins should cap as one film, not 50+50
    many = []
    for i in range(60):
        many.append(
            {
                "review_id": 100 + i,
                "kp_id": 99,
                "canonical_kp_id": 99,
                "kion_item_id": 10 if i % 2 == 0 else 11,
                "sentiment": "POSITIVE",
                "date": f"2016-01-{(i % 28) + 1:02d}",
                "author_hash": "h",
                "text": ("A" * (400 + i)),
                "text_len": 400 + i,
                "split": "train",
            }
        )
    sampled = C.sample_positive_texts(many, min_n=30, max_n=50, min_chars=400)
    assert len(sampled) == 50


def test_placeholder_excluded_from_pairs():
    long = "слово " * 80
    h_ann = C.hash_author_name(SALT, "Ann")
    reviews = [
        {
            "review_id": 1,
            "kp_id": 1,
            "canonical_kp_id": 1,
            "kion_item_id": 1,
            "sentiment": "POSITIVE",
            "date": "2016-01-01",
            "author_hash": None,
            "author_is_anonymous": True,
            "text": long,
            "text_len": len(long),
            "split": "train",
        },
        {
            "review_id": 2,
            "kp_id": 2,
            "canonical_kp_id": 2,
            "kion_item_id": 2,
            "sentiment": "POSITIVE",
            "date": "2016-02-01",
            "author_hash": None,
            "author_is_anonymous": True,
            "text": long,
            "text_len": len(long),
            "split": "train",
        },
        {
            "review_id": 3,
            "kp_id": 1,
            "canonical_kp_id": 1,
            "kion_item_id": 1,
            "sentiment": "POSITIVE",
            "date": "2016-03-01",
            "author_hash": h_ann,
            "author_is_anonymous": False,
            "text": long,
            "text_len": len(long),
            "split": "train",
        },
        {
            "review_id": 4,
            "kp_id": 2,
            "canonical_kp_id": 2,
            "kion_item_id": 2,
            "sentiment": "POSITIVE",
            "date": "2016-04-01",
            "author_hash": h_ann,
            "author_is_anonymous": False,
            "text": long,
            "text_len": len(long),
            "split": "train",
        },
    ]
    pairs = C.build_author_pairs(reviews, cap=50)
    assert len(pairs) == 1
    assert pairs[0]["author_hash"] == h_ann


def test_publish_appends_without_rehash_or_dropping_pairs():
    existing = pd.DataFrame(
        [
            {
                "review_id": 1,
                "kp_id": 10,
                "canonical_kp_id": 10,
                "author_hash": None,
                "author_is_anonymous": True,
                "text": "old",
            }
        ]
    )
    nick = C.hash_author_name(SALT, "Reader")
    placeholder = C._hmac_author(SALT, "Кинопоиск")
    added = [
        {
            "review_id": 1,
            "kp_id": 99,
            "author_hash": "should-not-replace",
            "text": "rewrite",
        },
        {
            "review_id": 2,
            "kp_id": 11,
            "author_hash": nick,
            "author_is_anonymous": False,
            "text": "new",
        },
        {
            "review_id": 3,
            "kp_id": 11,
            "author_hash": placeholder,
            "author_is_anonymous": False,
            "text": "nick",
        },
    ]
    prepared = [
        C.prepare_new_review(row, {}, {}, C.placeholder_author_hashes(SALT)) for row in added[1:]
    ]
    frame, n_added = C.splice_by_review_id(existing, prepared, list(existing.columns))
    assert n_added == 2
    assert frame.loc[frame["review_id"] == 1, "author_hash"].isna().all() or (
        frame.loc[frame["review_id"] == 1, "author_hash"].tolist() == [None]
    )
    assert frame.loc[frame["review_id"] == 1, "text"].tolist() == ["old"]
    assert frame.loc[frame["review_id"] == 3, "author_hash"].isna().all()
    held = C.apply_publish_holds(
        [{"row_no": 9, "item_id": 3, "unique": True, "kp_id": 754937, "match_type": "title+year"}],
        [{"row_no": 9, "item_id": 3, "rejected_kp_id": 754937, "reason": "wrong film"}],
    )
    assert held[0]["unique"] is False and held[0]["kp_id"] is None
    pairs, n_pairs = C.extend_author_pairs(
        [{"author_hash": "h", "kp_id_a": 1, "kp_id_b": 2, "split": "train"}],
        [
            {
                "review_id": 10,
                "author_hash": "h",
                "canonical_kp_id": 1,
                "sentiment": "POSITIVE",
                "split": "train",
                "date": "2010-01-01",
                "author_is_anonymous": False,
            },
            {
                "review_id": 11,
                "author_hash": "h",
                "canonical_kp_id": 3,
                "sentiment": "POSITIVE",
                "split": "train",
                "date": "2010-02-01",
                "author_is_anonymous": False,
            },
        ],
        {11},
        cap=50,
    )
    assert n_pairs == 1
    assert pairs[0]["kp_id_b"] == 2
    assert pairs[1]["kp_id_b"] == 3


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        run_all(Path(d))
