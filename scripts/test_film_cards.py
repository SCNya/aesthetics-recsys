"""Film-card ratings are joined from GET /api/v2.2/films/{id}, not from review likes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from kp_collect.film_cards import (  # noqa: E402
    attach_film_ratings,
    fetch_missing_film_cards,
    index_cached_film_cards,
    missing_film_card_ids,
    parse_film_card,
)


def test_parse_film_card_keeps_null_critics():
    card = parse_film_card(
        {
            "kinopoiskId": 105802,
            "ratingKinopoisk": 6.2,
            "ratingKinopoiskVoteCount": 377,
            "ratingImdb": 4.9,
            "ratingFilmCritics": None,
        }
    )
    assert card["kp_id"] == 105802
    assert card["film_rating"] == 6.2
    assert card["film_rating_votes"] == 377
    assert card["rating_imdb"] == 4.9
    assert card["rating_film_critics"] is None
    assert card["status"] == 200


def test_review_likes_are_not_a_film_rating():
    row = {
        "review_id": 1,
        "kp_id": 10,
        "author_hash": "abc",
        "positive_rating": 60,
        "negative_rating": 2,
        "film_rating": None,
    }
    out = attach_film_ratings([row], {})[0]
    assert out["film_rating"] is None
    assert out["author_hash"] == "abc"
    assert out["positive_rating"] == 60


def test_attach_uses_card_and_does_not_touch_hash():
    cards = {
        10: {
            "kp_id": 10,
            "status": 200,
            "film_rating": 7.1,
            "film_rating_votes": 12,
            "rating_imdb": 6.0,
            "rating_film_critics": 5.5,
        }
    }
    row = {"review_id": 1, "kp_id": 10, "author_hash": "abc", "film_rating": None}
    out = attach_film_ratings([row], cards)[0]
    assert out["film_rating"] == 7.1
    assert out["film_rating_votes"] == 12
    assert out["rating_imdb"] == 6.0
    assert out["rating_film_critics"] == 5.5
    assert out["author_hash"] == "abc"


def test_missing_skips_cached_card_not_review_page(tmp_path: Path):
    cache = tmp_path / "api_cache"
    cache.mkdir()
    (cache / "card.json").write_text(
        json.dumps(
            {
                "endpoint": "/api/v2.2/films/10",
                "status": 200,
                "body": {
                    "kinopoiskId": 10,
                    "ratingKinopoisk": 8.0,
                    "ratingKinopoiskVoteCount": 3,
                    "ratingImdb": None,
                    "ratingFilmCritics": None,
                },
            }
        ),
        encoding="utf-8",
    )
    (cache / "reviews.json").write_text(
        json.dumps(
            {
                "endpoint": "/api/v2.2/films/11/reviews",
                "status": 200,
                "body": {"items": []},
            }
        ),
        encoding="utf-8",
    )
    (cache / "missing.json").write_text(
        json.dumps({"endpoint": "/api/v2.2/films/12", "status": 404, "body": ""}),
        encoding="utf-8",
    )
    indexed = index_cached_film_cards(cache)
    assert set(indexed) == {10, 12}
    assert indexed[12]["status"] == 404
    assert indexed[12]["film_rating"] is None
    assert missing_film_card_ids([10, 11, 12], indexed) == [11]


def test_fetch_calls_only_missing():
    class Fake:
        def __init__(self):
            self.calls = []

        def get_film(self, kp_id):
            self.calls.append(int(kp_id))
            return {
                "status": 200,
                "cached": False,
                "body": {
                    "kinopoiskId": int(kp_id),
                    "ratingKinopoisk": 5.0,
                    "ratingKinopoiskVoteCount": 1,
                    "ratingImdb": None,
                    "ratingFilmCritics": None,
                },
            }

    fake = Fake()
    stats = fetch_missing_film_cards(fake, [10, 11], indexed={10: {"status": 200, "kp_id": 10}})
    assert fake.calls == [11]
    assert stats["n_fetched"] == 1
    assert stats["n_skipped_cached"] == 1
    assert stats["fetched"][11]["film_rating"] == 5.0


def test_collector_film_cards_skips_cached_id(tmp_path: Path):
    import kp_unofficial_collect as C

    root = tmp_path / "root"
    cache = root / "dataset" / "raw" / "api_cache"
    cache.mkdir(parents=True)
    (cache / "card.json").write_text(
        json.dumps(
            {
                "endpoint": "/api/v2.2/films/10",
                "status": 200,
                "body": {
                    "kinopoiskId": 10,
                    "ratingKinopoisk": 8.0,
                    "ratingKinopoiskVoteCount": 4,
                    "ratingImdb": 7.0,
                    "ratingFilmCritics": None,
                },
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "out"
    films = out / "reviews" / "films"
    films.mkdir(parents=True)
    for kp_id in (10, 11):
        (films / f"{kp_id}.json").write_text(
            json.dumps({"kp_id": kp_id, "reviews": [{"review_id": kp_id, "author_hash": "keep"}]}),
            encoding="utf-8",
        )

    class Fake:
        def __init__(self):
            self.calls = []

        def get_film(self, kp_id):
            self.calls.append(int(kp_id))
            return {
                "status": 200,
                "cached": False,
                "body": {
                    "kinopoiskId": int(kp_id),
                    "ratingKinopoisk": 5.5,
                    "ratingKinopoiskVoteCount": 2,
                    "ratingImdb": None,
                    "ratingFilmCritics": None,
                },
            }

    fake = Fake()
    cfg = C.CollectConfig(
        out=out,
        root=root,
        worklist=tmp_path / "missing.csv",
        salt_path=tmp_path / "nosalt",
        offline=False,
    )
    summary = C.UnofficialCollector(cfg, client=fake, salt=b"ab" * 32).run_film_cards()
    assert fake.calls == [11]
    assert summary["n_wanted"] == 2
    assert summary["n_fetched"] == 1
    assert summary["n_cached"] == 2
    stored = json.loads((films / "10.json").read_text(encoding="utf-8"))
    assert stored["reviews"][0]["author_hash"] == "keep"


if __name__ == "__main__":
    test_parse_film_card_keeps_null_critics()
    test_review_likes_are_not_a_film_rating()
    test_attach_uses_card_and_does_not_touch_hash()
    import tempfile

    with tempfile.TemporaryDirectory() as raw:
        test_missing_skips_cached_card_not_review_page(Path(raw))
    test_fetch_calls_only_missing()
    with tempfile.TemporaryDirectory() as raw:
        test_collector_film_cards_skips_cached_id(Path(raw))
    print("ALL_FILM_CARD_TESTS_PASSED")
