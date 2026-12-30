#!/usr/bin/env python3
"""Offline tests for Kion title-suffix cleanup."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path("/workspace/kp")
sys.path.insert(0, str(ROOT / "scripts"))

from kion_titles import clean_kion_title, combine_title_and_original, report_worklist_cleanup


def test_clean_examples():
    c = clean_kion_title("Капитан Фантастик (с тифлокомментарием)")
    assert c.cleaned_query == "Капитан Фантастик"
    assert c.is_accessible_version is True
    assert "accessible" in c.cleanup_rules

    c = clean_kion_title("Papillon (with Audio Description)")
    assert c.cleaned_query == "Papillon"
    assert c.is_accessible_version is True

    c = clean_kion_title("Тайна семьи монстров (жестовым языком)")
    assert c.cleaned_query == "Тайна семьи монстров"
    assert c.is_accessible_version is True

    c = clean_kion_title("[4К] Сокровища планеты. Гондурас. По следам Майя")
    assert c.cleaned_query == "Сокровища планеты. Гондурас. По следам Майя"
    assert c.is_accessible_version is False
    assert "format_4k_prefix" in c.cleanup_rules

    c = clean_kion_title("Приходите завтра (цветная версия)")
    assert c.cleaned_query == "Приходите завтра"
    assert "version" in c.cleanup_rules

    c = clean_kion_title("Последняя надежда (без цензуры)")
    assert c.cleaned_query == "Последняя надежда"

    c = clean_kion_title("Фильм (субтитры)")
    assert c.cleaned_query == "Фильм"

    # years, ages, countries stay
    assert clean_kion_title("Подкидыш (2019)").cleaned_query == "Подкидыш (2019)"
    assert clean_kion_title("Сказка (3-6 лет)").cleaned_query == "Сказка (3-6 лет)"
    assert clean_kion_title("Знаки").cleaned_query == "Знаки"
    assert clean_kion_title("Знаки").changed is False


def test_combine_and_report():
    info = combine_title_and_original(
        "Капитан Фантастик (с тифлокомментарием)",
        "Captain Fantastic (with Audio Description)",
    )
    assert info["cleaned_query"] == "Капитан Фантастик"
    assert info["cleaned_original"] == "Captain Fantastic"
    assert info["is_accessible_version"] is True
    assert info["changed"] is True

    rows = [
        {"row_no": 1, "item_id": 1, "title": "Знаки", "original_title": "Signs"},
        {"row_no": 2, "item_id": 2, "title": "Знаки (жестовым языком)", "original_title": "Signs (Sign Language)"},
        {"row_no": 3, "item_id": 3, "title": "[4K] Документальный", "original_title": ""},
    ]
    report = report_worklist_cleanup(rows)
    assert report["n_rows"] == 3
    assert report["n_changed"] == 2
    assert report["n_accessible"] == 1
    assert report["by_rule"]["accessible"] == 1
    assert report["by_rule"]["format_4k_prefix"] == 1


def run_all():
    test_clean_examples()
    test_combine_and_report()
    print("test_kion_titles: ok")


if __name__ == "__main__":
    run_all()
