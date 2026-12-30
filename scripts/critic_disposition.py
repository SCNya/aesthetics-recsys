"""Which critic candidates the external judge must see.

judge — a title collision, a quote with no year, or a film page that is not
already ruled out. accept — one card, quote and year, no contradicting flag.
reject — the collector already knows this is not the film, or a hard flag.
hold — no text yet. Not a decision and not a question.
"""
from __future__ import annotations

JUDGE = "judge"
ACCEPT = "accept"
REJECT = "reject"
HOLD = "hold"

LOCAL_REJECT_TYPES = {
    "seance_other_film",
    "daily_other_film",
    "seance_excluded",
    "daily_excluded",
    "brfrd_year_mismatch",
}
LOCAL_REJECT_FLAGS = {
    "other_film",
    "year_mismatch",
    "essay",
    "interview",
    "listicle",
    "festival_recap",
    "chronicle",
    "episode",
    "news",
    "missing_text",
    "sequel",
}
LOCAL_ACCEPT_TYPES = {"brfrd_quote+year"}


def _flags(rec: dict) -> set[str]:
    raw = rec.get("auto_flags") or ""
    if isinstance(raw, (list, tuple, set)):
        return {str(part) for part in raw if part}
    return {part for part in str(raw).split("|") if part}


def _false(value) -> bool:
    if value is False:
        return True
    return str(value).strip().lower() == "false"


def _has_text(rec: dict) -> bool:
    if str(rec.get("cache_status") or "") == "missing":
        return False
    return bool(str(rec.get("text") or rec.get("snippet") or "").strip())


def queue_disposition(rec: dict) -> str:
    """Return judge, accept, reject, or hold. Only judge enters the review queue."""
    if not _has_text(rec):
        return HOLD
    match_type = str(rec.get("match_type") or "")
    flags = _flags(rec)
    if (
        match_type in LOCAL_REJECT_TYPES
        or "year_mismatch" in match_type
        or _false(rec.get("about_film"))
        or str(rec.get("class") or "") == "exclude"
        or flags & LOCAL_REJECT_FLAGS
    ):
        return REJECT
    if match_type in LOCAL_ACCEPT_TYPES and not (flags & {"ambiguous", "other_title_mention"}):
        return ACCEPT
    return JUDGE


def local_reason(rec: dict, disposition: str) -> str:
    if disposition == ACCEPT:
        return "local: quote+year, one card"
    flags = "|".join(sorted(_flags(rec)))
    match_type = str(rec.get("match_type") or "")
    bits = [bit for bit in (match_type, flags) if bit]
    return "local: " + ", ".join(bits)
