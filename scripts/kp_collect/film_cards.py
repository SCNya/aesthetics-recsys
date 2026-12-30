"""Film-card ratings from GET /api/v2.2/films/{id}.

Review likes are not a film rating. A cached review page is not a film card.
The fetch calls only ids that have no cached card. Joining does not touch
author_hash.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

_FILM_CARD = re.compile(r"^/api/v2\.2/films/(\d+)$")

RATING_COLUMNS = (
    "film_rating",
    "film_rating_votes",
    "rating_imdb",
    "rating_film_critics",
)


def film_card_endpoint(kp_id: int) -> str:
    return f"/api/v2.2/films/{int(kp_id)}"


def _number(value: Any, *, as_int: bool = False) -> Optional[float | int]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        text = value.strip().replace(",", ".")
        if not text:
            return None
        value = text
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number:  # NaN
        return None
    if as_int:
        return int(number)
    return number


def parse_film_card(body: Any, *, status: int = 200, kp_id: Optional[int] = None) -> dict:
    """Ratings from a film card. A non-dict body has no rating."""
    doc = body if isinstance(body, dict) else {}
    parsed_id = kp_id if kp_id is not None else _number(doc.get("kinopoiskId"), as_int=True)
    return {
        "kp_id": None if parsed_id is None else int(parsed_id),
        "status": int(status),
        "film_rating": _number(doc.get("ratingKinopoisk")),
        "film_rating_votes": _number(doc.get("ratingKinopoiskVoteCount"), as_int=True),
        "rating_imdb": _number(doc.get("ratingImdb")),
        "rating_film_critics": _number(doc.get("ratingFilmCritics")),
    }


def index_cached_film_cards(cache_dir: Path) -> dict[int, dict]:
    """200 and 404 film cards. A /reviews page is not a card."""
    indexed: dict[int, dict] = {}
    root = Path(cache_dir)
    if not root.is_dir():
        return indexed
    for path in root.rglob("*.json"):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(doc, dict):
            continue
        match = _FILM_CARD.match(str(doc.get("endpoint") or ""))
        if not match:
            continue
        status = doc.get("status")
        try:
            status_i = int(status)
        except (TypeError, ValueError):
            continue
        if status_i not in (200, 404):
            continue
        card = parse_film_card(doc.get("body"), status=status_i, kp_id=int(match.group(1)))
        if card["kp_id"] is None:
            continue
        indexed[int(card["kp_id"])] = card
    return indexed


def missing_film_card_ids(wanted: list[int], indexed: dict[int, dict]) -> list[int]:
    missing = []
    seen = set()
    for raw in wanted:
        try:
            kp_id = int(raw)
        except (TypeError, ValueError):
            continue
        if kp_id in seen:
            continue
        seen.add(kp_id)
        if kp_id not in indexed:
            missing.append(kp_id)
    return missing


def attach_film_ratings(rows: list[dict], cards: dict[int, dict]) -> list[dict]:
    """Fill film ratings from a 200 card. Leave author_hash and review likes alone.

    A missing card does not wipe a rating already on the row.
    """
    out = []
    for row in rows:
        rec = dict(row)
        try:
            kp_id = int(rec.get("kp_id"))
        except (TypeError, ValueError):
            out.append(rec)
            continue
        card = cards.get(kp_id)
        if not card or card.get("status") != 200:
            out.append(rec)
            continue
        for col in RATING_COLUMNS:
            rec[col] = card.get(col)
        out.append(rec)
    return out


def fetch_missing_film_cards(client: Any, wanted: list[int], indexed: dict[int, dict]) -> dict:
    """Call get_film only for ids with no cached card. Does not hash authors."""
    missing = missing_film_card_ids(wanted, indexed)
    fetched: dict[int, dict] = {}
    for kp_id in missing:
        resp = client.get_film(kp_id)
        status = resp.get("status") if isinstance(resp, dict) else None
        try:
            status_i = int(status) if status is not None else 0
        except (TypeError, ValueError):
            status_i = 0
        body = resp.get("body") if isinstance(resp, dict) else None
        fetched[kp_id] = parse_film_card(body, status=status_i, kp_id=kp_id)
    return {
        "n_wanted": len({int(x) for x in wanted}),
        "n_skipped_cached": len({int(x) for x in wanted}) - len(missing),
        "n_fetched": len(fetched),
        "n_missing": len(missing),
        "fetched": fetched,
    }
