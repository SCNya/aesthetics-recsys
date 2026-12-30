"""Experiment mask: lemmas and word boundaries, not the published sample."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from kp_collect.lemma_mask import mask_titles_by_lemma


def lem(word: str) -> str:
    table = {
        "матрицы": "матрица",
        "матрице": "матрица",
        "матрица": "матрица",
        "любовь": "любовь",
        "любовью": "любовь",
    }
    return table.get(word.casefold(), word.casefold())


def test_inflected_title_is_masked_inside_a_word_is_not():
    text = "В Матрице лучше, чем матрицы, но Матрицафон не фильм."
    masked = mask_titles_by_lemma(text, ["Матрица"], lem, common_lemmas=set())
    assert "Матрице" not in masked
    assert "матрицы" not in masked
    assert "Матрицафон" in masked
    assert masked.count("[FILM]") == 2


def test_common_alias_only_when_quoted_or_capitalised():
    aliases = ["Любовь"]
    common = {"любовь"}
    plain = mask_titles_by_lemma("это любовь к фильму", aliases, lem, common_lemmas=common)
    quoted = mask_titles_by_lemma("смотрел «Любовь» вчера", aliases, lem, common_lemmas=common)
    capital = mask_titles_by_lemma("Любовь сильнее страха", aliases, lem, common_lemmas=common)
    assert "любовь" in plain
    assert "[FILM]" not in plain
    assert "«[FILM]»" in quoted
    assert capital.startswith("[FILM]")


def run_all() -> None:
    test_inflected_title_is_masked_inside_a_word_is_not()
    test_common_alias_only_when_quoted_or_capitalised()
    print("ALL_LEMMA_MASK_TESTS_PASSED")


if __name__ == "__main__":
    run_all()
