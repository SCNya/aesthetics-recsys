"""Lemma title mask for experiments. Do not bake this into texts_sample."""

from __future__ import annotations

import re
from typing import Callable, Optional

_WORD = re.compile(r"\w+", re.UNICODE)
_OPEN_QUOTE = frozenset("«„“\"'")
_CLOSE_QUOTE = frozenset("»“”\"'")


def mask_titles_by_lemma(
    text: str,
    aliases: list[str],
    lemmatize: Callable[[str], str],
    common_lemmas: Optional[set[str]] = None,
    token: str = "[FILM]",
) -> str:
    """Replace title mentions by lemma, on word boundaries only.

    A one-word alias whose lemma is in ``common_lemmas`` is masked only when
    that occurrence is capitalised or inside quotes. Other aliases, including
    inflected forms, are masked wherever the lemma sequence matches. This is
    an experiment function: the collector still writes the regex mask.
    """
    if not text or not aliases:
        return text
    common = {str(item).casefold() for item in (common_lemmas or set())}
    sequences = []
    for alias in aliases:
        parts = _WORD.findall(str(alias))
        if not parts:
            continue
        sequences.append(tuple(lemmatize(part) for part in parts))
    sequences.sort(key=len, reverse=True)
    if not sequences:
        return text

    pieces: list[str] = []
    quote = 0
    cursor = 0
    words = list(_WORD.finditer(text))
    index = 0
    while index < len(words):
        match = words[index]
        pieces.append(text[cursor:match.start()])
        quote = _quote_depth(text[cursor:match.start()], quote)
        lemmas = [lemmatize(item.group(0)) for item in words[index:]]
        taken = _match_len(lemmas, sequences, common, words[index].group(0), quote > 0)
        if taken:
            pieces.append(token)
            cursor = words[index + taken - 1].end()
            index += taken
            continue
        pieces.append(match.group(0))
        cursor = match.end()
        index += 1
    pieces.append(text[cursor:])
    return "".join(pieces)


def _quote_depth(fragment: str, quote: int) -> int:
    for char in fragment:
        if char in _OPEN_QUOTE and char not in _CLOSE_QUOTE:
            quote += 1
        elif char in _CLOSE_QUOTE and char not in _OPEN_QUOTE:
            quote = max(0, quote - 1)
        elif char in _OPEN_QUOTE:
            quote = 0 if quote else 1
    return quote


def _match_len(
    lemmas: list[str],
    sequences: list[tuple[str, ...]],
    common: set[str],
    surface: str,
    in_quotes: bool,
) -> int:
    for seq in sequences:
        n = len(seq)
        if n > len(lemmas) or tuple(lemmas[:n]) != seq:
            continue
        if n == 1 and seq[0].casefold() in common:
            if not in_quotes and not surface[:1].isupper():
                continue
        return n
    return 0
