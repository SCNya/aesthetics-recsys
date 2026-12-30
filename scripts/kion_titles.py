#!/usr/bin/env python3
"""Clean catalog suffixes from Kion titles for matching and search.

Used inline by the Kinopoisk matcher (default on) and the critics matcher.
The raw Kion title is never overwritten in outputs. Accessibility /
sign-language / audio-description variants are flagged so they can share
a Kinopoisk film id without becoming a second film (leakage / duplicates).

Patterns were derived from the full Kion worklist (15,706 titles). Years,
age labels, country names and other content in parentheses are left intact.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Optional

# --- rules, applied repeatedly until the string is stable ---

ACCESSIBLE_PAREN = re.compile(
    r"""
    \s*[\(\[]\s*(?:
        жестовым\s+языком |
        с\s+тифлокомментарием(?:[^)\]]*)? |
        с\s+сурдопереводом |
        (?:с\s+)?аудио(?:коммент(?:арием|ария)?|дескрипц(?:ией|ия)) |
        sign\s+language |
        with\s+audio\s+description[^)\]]*
    )\s*[\)\]]
    """,
    flags=re.IGNORECASE | re.VERBOSE,
)

FORMAT_PREFIX = re.compile(r"^\s*[\[\()]+\s*4[kк]\s*[\]\)]+\s*", flags=re.IGNORECASE)
FORMAT_PAREN = re.compile(r"\s*[\(\[]\s*(?:4[kк]|3d|hd|uhd)\s*[\)\]]", flags=re.IGNORECASE)

SUBTITLES_PAREN = re.compile(
    r"""
    \s*[\(\[]\s*(?:
        субтитры |
        с\s+[^\s)\]]+\s+субтитрами |
        на\s+[^\s)\]]+\s+языке(?:\s+с\s+[^\s)\]]+\s+субтитрами)?
    )\s*[\)\]]
    """,
    flags=re.IGNORECASE | re.VERBOSE,
)

VERSION_PAREN = re.compile(
    r"""
    \s*[\(\[]\s*(?:
        полная\s+версия |
        full\s+version |
        расширенная\s+версия |
        режисс[её]рская\s+версия |
        director'?s\s+cut |
        цветная\s+версия |
        без\s+цензуры |
        в\s+озвучке[^)\]]*
    )\s*[\)\]]
    """,
    flags=re.IGNORECASE | re.VERBOSE,
)

# Trailing "3D" / "4K" tokens not already in brackets (rare).
FORMAT_TRAILING = re.compile(r"(?i)(?:\s+[-–—:]?\s*|\s+)(?:3d|4k|4к)\s*$")

RULES: tuple[tuple[str, re.Pattern[str], bool], ...] = (
    ("accessible", ACCESSIBLE_PAREN, True),
    ("format_4k_prefix", FORMAT_PREFIX, False),
    ("format_token", FORMAT_PAREN, False),
    ("subtitles_or_language", SUBTITLES_PAREN, False),
    ("version", VERSION_PAREN, False),
    ("format_trailing", FORMAT_TRAILING, False),
)


@dataclass
class TitleCleanup:
    raw: str
    cleaned_query: str
    cleanup_rules: list[str] = field(default_factory=list)
    is_accessible_version: bool = False

    @property
    def changed(self) -> bool:
        return (self.cleaned_query or "") != (self.raw or "").strip()


def _apply_once(text: str) -> tuple[str, list[str], bool]:
    rules: list[str] = []
    accessible = False
    out = text
    for name, pat, is_acc in RULES:
        new, n = pat.subn(" ", out)
        if n:
            out = new
            if name not in rules:
                rules.append(name)
            if is_acc:
                accessible = True
    out = re.sub(r"\s+", " ", out).strip(" \t-–—")
    return out, rules, accessible


def clean_kion_title(title: Optional[str]) -> TitleCleanup:
    """Return a cleaned search/match query for one Kion title or original_title."""
    raw = "" if title is None else str(title).strip()
    if not raw or raw.lower() in {"nan", "none"}:
        return TitleCleanup(raw=raw, cleaned_query="")
    cur = raw
    seen: list[str] = []
    accessible = False
    for _ in range(8):
        nxt, rules, acc = _apply_once(cur)
        for r in rules:
            if r not in seen:
                seen.append(r)
        accessible = accessible or acc
        if nxt == cur:
            break
        cur = nxt
    return TitleCleanup(
        raw=raw,
        cleaned_query=cur,
        cleanup_rules=seen,
        is_accessible_version=accessible,
    )


def combine_title_and_original(title: Optional[str], original: Optional[str]) -> dict:
    """Cleanup both sides of a worklist row for a matcher."""
    t = clean_kion_title(title)
    o = clean_kion_title(original)
    rules = list(t.cleanup_rules)
    for r in o.cleanup_rules:
        if r not in rules:
            rules.append(r)
    return {
        "title_raw": t.raw,
        "original_raw": o.raw,
        "cleaned_query": t.cleaned_query,
        "cleaned_original": o.cleaned_query,
        "cleanup_rules": rules,
        "is_accessible_version": bool(t.is_accessible_version or o.is_accessible_version),
        "changed": t.changed or o.changed,
    }


def report_worklist_cleanup(rows: Iterable[dict]) -> dict:
    """Offline summary: how many worklist rows change, by rule."""
    from collections import Counter

    by_rule: Counter[str] = Counter()
    changed_rows: list[dict] = []
    n = 0
    for row in rows:
        n += 1
        info = combine_title_and_original(row.get("title"), row.get("original_title"))
        if not info["changed"]:
            continue
        for r in info["cleanup_rules"]:
            by_rule[r] += 1
        changed_rows.append(
            {
                "row_no": row.get("row_no"),
                "item_id": row.get("item_id"),
                "title": info["title_raw"],
                "original_title": info["original_raw"],
                "cleaned_query": info["cleaned_query"],
                "cleaned_original": info["cleaned_original"],
                "cleanup_rules": list(info["cleanup_rules"]),
                "is_accessible_version": info["is_accessible_version"],
            }
        )
    return {
        "n_rows": n,
        "n_changed": len(changed_rows),
        "by_rule": dict(by_rule),
        "n_accessible": sum(1 for r in changed_rows if r["is_accessible_version"]),
        "rows": changed_rows,
    }
