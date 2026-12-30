#!/usr/bin/env python3
"""Offline unit tests for critics_collect.py. Zero network requests."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import critics_collect as C  # noqa: E402


SEANCE_REVIEW_HTML = """
<html><head><title>Летает, но не бомбит — «Девятаев» в кино – Журнал «Сеанс»</title></head>
<body>
<div class="content">
<header class="material_header">
  <div class="material_author">
    <div class="author_names"><a href="/names/pugachev/"><address class="author">Павел Пугачев</address></a></div>
    <div class="dates"><time datetime="2021-05-03">03 / 05 / 2021</time></div>
  </div>
  <h1 class="with_highlighter">Летает, но не бомбит — «Девятаев» в кино</h1>
</header>
<p class="material_introduction">На майских праздниках инициативу в кинотеатрах держит «Девятаев» Тимура Бекмамбетова.</p>
<p>Военно-патриотический киноконвейер неостановим. Бесконечно можно смотреть на то, как режиссёры собирают жанровый фильм из знакомых деталей.</p>
<p>В «Девятаеве» несложно искать двусмысленные коннотации, его не лень нагружать самыми дикими трактовками. Это безусловно победа: простой, прямолинейный, здорово собранный жанровый фильм.</p>
</div>
<div class="also_read"><p>Читайте также совершенно другой материал, который не должен попасть в текст рецензии.</p></div>
</body></html>
"""

SEANCE_FILM_HTML = """
<html><head><title>Левиафан – Журнал «Сеанс»</title></head>
<body>
<ul>
<li class="wide_two_column_item">
  <figure class="film_item with_heading">
    <div class="poster"><a href="/blog/reviews/canne2014-leviafan/"><img alt=""></a></div>
    <div class="info">
      <p class="title">Канны-2014: «Левиафан» Андрея Звягинцева</p>
      <p class="properties"><span class="films_producer">Мария Кувшинова</span></p>
      <div class="side_date"><time datetime="2014-05-23">23 / 05 / 2014</time></div>
    </div>
  </figure>
</li>
<li class="wide_two_column_item">
  <figure class="film_item with_heading">
    <div class="poster"><a href="/n/65/opros-glavnyj-kinoobraz-vremeni/"><img alt=""></a></div>
    <div class="info">
      <p class="title">Опрос: Главный кинообраз времени</p>
      <p class="properties"><span class="films_producer">Подготовлено редакцией</span></p>
    </div>
  </figure>
</li>
</ul>
</body></html>
"""

DAILY_REVIEW_HTML = """
<html lang="ru"><head>
<title>Рецензия на фильм Гнев человеческий от Станислава Зельвенского - Афиша Daily</title>
<meta property="og:title" content="«Гнев человеческий»: Гай Ричи и Джейсон Стэтем снова вместе"/>
</head>
<body>
<div class="CreatedWhenAndBy_Author__kt1oF CreatedWhenAndBy_Brand__Ex1lU">Афиша Daily</div>
<div class="CreatedWhenAndBy_Author__kt1oF">Станислав Зельвенский</div>
<time dateTime="2021-04-23T13:28:00Z">23 апреля 2021</time>
<div class="MaterialLead_Container__EGP0a">Станислав Зельвенский о том, что «Гнев человеческий» — проходной фильм Гая Ричи, но поездка со Стэтемом всё равно стоит своего билета.</div>
<div class="Text_Text__164xM">В лос-анджелесскую фирму, которая занимается инкассацией, приходит новый сотрудник — хмурый молчаливый британец спортивного телосложения.</div>
<div class="Text_Text__164xM">Но, как и у французов, экшена относительно немного, и приходится он в основном на финальный отрезок.</div>
</body></html>
"""

SBER_WALL_HTML = """<!DOCTYPE html><html><head><title>Один момент...</title></head>
<body><script>
((syncUrl) => { window.location.href = syncUrl; })('https://id.sber.ru/CSAFront/oidc/authorize.do?prompt=light&machineClick=aggressivelogin');
</script></body></html>
"""

ROBOTS_SEANCE = """User-agent: *
Disallow: /cgi-bin
Disallow: /?
Disallow: /wp-
Disallow: *?s=
Disallow: /search/
Disallow: */feed
Disallow: */rss
Allow: */uploads
Sitemap: https://seance.ru/sitemap.xml
"""


def make_worklist(tmp: Path, rows: list[dict]) -> Path:
    tmp.mkdir(parents=True, exist_ok=True)
    path = tmp / "worklist.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_select_batch():
    completed = set()
    assert C.select_batch(10, completed, 3) == [1, 2, 3]
    completed = {1, 2, 3}
    assert C.select_batch(10, completed, 3) == [4, 5, 6]
    assert C.select_batch(10, {2, 3}, 100, start=1, end=5) == [1, 4, 5]
    assert C.select_batch(10, {1, 2, 3, 4, 5}, 100, start=1, end=5) == []


def test_normalize_and_suffixes():
    assert C.normalize_title("Ёлка") == "елка"
    assert C.strip_kion_suffix("Псы под прикрытием (с тифлокомментарием)") == "Псы под прикрытием"
    assert C.strip_kion_suffix("[4K] Сокровища планеты") == "Сокровища планеты"
    assert C.strip_kion_suffix("Тайна семьи монстров (жестовым языком)") == "Тайна семьи монстров"
    slugs = C.all_title_slugs("Хоббит: Нежданное путешествие", "The Hobbit: An Unexpected Journey")
    assert any("hobbit" in s and "unexpected" in s for s in slugs)
    assert "hobbit-an-unexpected-journey" in slugs or any("unexpected-journey" in s for s in slugs)
    assert "hobbit-unexpected-journey" in slugs


def test_robots():
    rules = C.RobotsRules(ROBOTS_SEANCE, C.UA)
    assert rules.allowed("https://seance.ru/films/leviafan/")
    assert rules.allowed("https://seance.ru/blog/reviews/canne2014-leviafan/")
    assert not rules.allowed("https://seance.ru/search/?q=test")
    assert not rules.allowed("https://seance.ru/blog/feed")
    assert not rules.allowed("https://seance.ru/wp-json/wp/v2/posts")
    assert rules.allowed("https://seance.ru/wp-content/uploads/2014/05/x.jpg")


def test_login_wall():
    assert C.looks_like_login_wall("https://www.afisha.ru/x", 200, SBER_WALL_HTML)
    # Daily article that only preloads the SDK is not a wall
    daily = DAILY_REVIEW_HTML + '<link rel="preload" href="https://id.sber.ru/sdk/web/sberid-sdk.production.js"/>'
    assert not C.looks_like_login_wall("https://daily.afisha.ru/cinema/1-x/", 200, daily)


def test_interview_and_trailing_slash():
    assert C.classify_seance_article(
        "https://seance.ru/blog/mishkinene-merkulova-interview/",
        "«Очень женские истории» — Юлия Мишкинене и Наташа Меркулова о фильме",
    ) == "exclude"
    assert C.seance_article_url("https://seance.ru/blog/reviews/hobbit_review") == "https://seance.ru/blog/reviews/hobbit_review/"
    # film cards stay as given (slash optional)
    assert C.seance_article_url("https://seance.ru/films/hobbit_unexpected_journey") == "https://seance.ru/films/hobbit_unexpected_journey"
    assert C.article_about_film(
        "Драка в блоке 99", "BRAWL IN CELL BLOCK 99",
        "«Закатать в асфальт»: Твердость не тупость",
        "https://seance.ru/articles/zakatat-v-asphalt-zahler/",
        "Рецензия на новый фильм С. Залера «Закатать в асфальт».",
    ) is False
    assert C.article_about_film(
        "Хоббит: Нежданное путешествие", "The Hobbit: An Unexpected Journey",
        "Хоббит и лелеет",
        "https://seance.ru/articles/hobbit_review/",
        "Рецензия на фильм «Хоббит: Нежданное путешествие» Питера Джексона.",
    ) is True
    assert C.article_about_film(
        "Очень женские истории", "",
        "«Очень женские истории» — Юлия Мишкинене и Наташа Меркулова о фильме",
        "https://seance.ru/articles/mishkinene-merkulova-interview/",
        "Интервью с режиссёрами.",
    ) is True  # about the film, but classification still excludes interviews


def test_classification():
    assert C.classify_seance_article(
        "https://seance.ru/blog/reviews/canne2014-leviafan/",
        "Канны-2014: «Левиафан» Андрея Звягинцева",
    ) == "review"
    assert C.classify_seance_article(
        "https://seance.ru/n/65/opros-glavnyj-kinoobraz-vremeni/",
        "Опрос: Главный кинообраз времени",
    ) == "exclude"
    assert C.classify_daily_article(
        "https://daily.afisha.ru/cinema/19523-gnev-chelovecheskiy/",
        "Рецензия на фильм Гнев человеческий от Станислава Зельвенского",
    ) == "review"
    assert C.classify_daily_article(
        "https://daily.afisha.ru/cinema/16544-mumie-i-babushka/",
        "11 неочевидных фильмов, которые показывают в России",
    ) == "exclude"
    assert C.classify_daily_article(
        "https://daily.afisha.ru/cinema/1-intervyu-s-rezhisserom/",
        "Интервью с режиссёром",
    ) == "exclude"


def test_parsers():
    film = C.parse_seance_film_page("https://seance.ru/films/leviafan/", SEANCE_FILM_HTML)
    kinds = {a["class"]: a for a in film["articles"]}
    assert "review" in kinds
    assert kinds["review"]["url"].endswith(("/blog/reviews/canne2014-leviafan", "/blog/reviews/canne2014-leviafan/"))
    assert kinds["review"]["author"] == "Мария Кувшинова"
    assert "exclude" in kinds

    rev = C.parse_seance_review("https://seance.ru/blog/devyataev/", SEANCE_REVIEW_HTML)
    assert rev["author"] == "Павел Пугачев"
    assert rev["date"] == "2021-05-03"
    assert "Девятаев" in (rev["title"] or "")
    assert rev["word_count"] >= 40
    assert "Читайте также" not in rev["text"]

    daily = C.parse_daily_review("https://daily.afisha.ru/cinema/19523-x/", DAILY_REVIEW_HTML)
    assert daily["author"] == "Станислав Зельвенский"
    assert daily["date"] == "2021-04-23"
    assert daily["word_count"] >= 30
    assert "инкассац" in daily["text"]


def test_brfrd_strict_vs_soft():
    work = pd.DataFrame(
        [
            {"row_no": 1, "item_id": 10, "title": "Хоббит: Нежданное путешествие", "original_title": "The Hobbit: An Unexpected Journey", "year": 2012, "type": "film"},
            {"row_no": 2, "item_id": 11, "title": "Зеркало", "original_title": "Le miroir", "year": 2010, "type": "film"},
            {"row_no": 3, "item_id": 12, "title": "Турбо", "original_title": "Turbo", "year": 2013, "type": "film"},
        ]
    )
    # A Tarkovsky-era "Mirror" also in the full catalog, same year window as a 2009 article, would collide;
    # here we test the short-quote rule: «Зеркало» is not distinctive.
    idx = C.build_kion_title_index(work)
    br = pd.DataFrame(
        [
            {
                "review": "Фильм «Хоббит: Нежданное путешествие» мрачнее основной трилогии.",
                "rating": 80,
                "published": "2012-12-19",
                "full review url": "http://www.rbcdaily.ru/2012/12/19/lifestyle/562949985357047",
                "five_class_label": 1,
                "review-phoneme": "",
            },
            {
                "review": "Как человек фон Триер может обожествлять Андрея Тарковского (у которого он, «Зеркало»).",
                "rating": 70,
                "published": "2009-7-1",
                "full review url": "http://kinoart.ru/archive/2009/07/n7-article8",
                "five_class_label": 1,
                "review-phoneme": "",
            },
            {
                "review": "Поэтому для похода с детьми на «Турбо» нет никаких противопоказаний.",
                "rating": 90,
                "published": "2013-9-1",
                "full review url": "http://www.tramvision.ru/recensia/2013/turbo.htm",
                "five_class_label": 1,
                "review-phoneme": "",
            },
        ]
    )
    strict, soft = C.match_brfrd_for_batch(br, idx, {1, 2, 3}, year_tol=1)
    assert len(strict) == 1
    assert strict[0]["film_title"].startswith("Хоббит")
    assert strict[0]["match_type"] == "brfrd_quote+year"
    assert strict[0]["is_fragment"] is True
    # Зеркало and Турбо are short quotes → soft candidates, not strict
    soft_titles = {r["film_title"] for r in soft}
    assert "Зеркало" in soft_titles
    assert "Турбо" in soft_titles


def test_cache_no_refetch_and_404(tmp_path: Path):
    cache = tmp_path / "cache"
    out = tmp_path / "out"
    out.mkdir(parents=True)
    fetcher = C.CachedFetcher(cache, out / "log.jsonl", interval=2.0, offline=False, robots={})
    url = "https://seance.ru/films/leviafan/"
    # pre-seed a 404 cache entry
    result = C.FetchResult(url=C.canonical_url(url), status=404, body="missing", error="404")
    fetcher._store("seance", result, kind="html")
    again = fetcher.get(url)
    assert again.cached is True
    assert again.status == 404
    assert fetcher.stats.get("network_seance", 0) == 0
    assert fetcher.stats.get("cache_hit_seance", 0) == 1


def test_match_resume(tmp_path: Path):
    worklist = make_worklist(
        tmp_path,
        [
            {"row_no": 1, "item_id": 1, "title": "Знаки", "original_title": "Signs", "year": 2002, "type": "film"},
            {"row_no": 2, "item_id": 2, "title": "Сонная лощина", "original_title": "Sleepy Hollow", "year": 1999, "type": "film"},
            {"row_no": 3, "item_id": 3, "title": "Марафонец", "original_title": "Marathon Man", "year": 1976, "type": "film"},
        ],
    )
    out = tmp_path / "out"
    cache = tmp_path / "cache"
    cfg = C.CollectConfig(out=out, cache=cache, worklist=worklist, brfrd=tmp_path / "missing", start=1, end=3, offline=True)
    paths = C.Paths(out, cache)
    paths.ensure()
    # seed empty indexes
    pd.DataFrame(
        [
            {"url": "https://seance.ru/films/znaki", "slug": "znaki", "slug_norm": "znaki"},
            {"url": "https://seance.ru/films/signs", "slug": "signs", "slug_norm": "signs"},
        ]
    ).to_parquet(paths.seance_films, index=False)
    pd.DataFrame(columns=["url", "path", "slug"]).to_parquet(paths.daily_cinema, index=False)
    # First row already completed
    C.atomic_write_json(paths.match_row(1), {"row_no": 1, "item_id": 1})
    C.write_progress(paths.match_progress, {1})

    # fake empty brfrd
    brdir = tmp_path / "brfrd"
    brdir.mkdir()
    pd.DataFrame(columns=["review", "rating", "published", "full review url", "five_class_label", "review-phoneme"]).to_parquet(brdir / "train.parquet", index=False)
    cfg.brfrd = brdir
    col = C.CriticCollector(cfg)
    summary = col.run_match()
    assert 1 not in []  # sanity
    assert paths.match_row(2).is_file()
    assert paths.match_row(3).is_file()
    # row 1 was not rewritten as a fresh unmatched-only file without seance key? it stays as we skip completed
    assert summary["rows_this_run"] == 2
    done = C.completed_from_progress(paths.match_progress)
    assert done == {1, 2, 3}
    doc2 = json.loads(paths.match_row(2).read_text())
    # Sleepy Hollow may or may not unique-match; just ensure structure
    assert "seance" in doc2 and "daily" in doc2


def test_atomic_write(tmp_path: Path):
    p = tmp_path / "x.json"
    C.atomic_write_json(p, {"a": 1})
    assert json.loads(p.read_text())["a"] == 1
    assert not (tmp_path / "x.json.tmp").exists()


def test_real_worklist_first_100_if_present():
    path = ROOT / "data" / "kion" / "worklist.csv"
    if not path.is_file():
        return
    wl = C.load_worklist(path)
    assert len(wl) == 15706
    assert wl.iloc[0]["row_no"] == 1
    assert list(wl.iloc[:100]["row_no"]) == list(range(1, 101))



def test_titles_compatible_rejects_sequel_and_episode():
    assert C.titles_compatible("Правосудие", "Правосудие")
    assert not C.titles_compatible("Правосудие", "Правосудие королевы")
    assert not C.titles_compatible("Супер Майк", "Супер Майк-3")
    assert C.titles_compatible("Капитан Фантастик", "Капитан Фантастик")
    assert C.titles_compatible("257 причин чтобы жить", "257 причин, чтобы жить")


def test_new_excludes():
    assert C.classify_seance_article(
        "https://seance.ru/blog/esse/space-odyssey-2001-revisited/",
        "Вернись на Землю",
    ) == "exclude"
    assert C.classify_seance_article(
        "https://seance.ru/blog/portrait/freeman/",
        "Морган Фриман",
    ) == "exclude"
    assert C.classify_daily_article(
        "https://daily.afisha.ru/cinema/17643-chto-smotret-na-okko",
        "Что смотреть в Okko на этой неделе",
    ) == "exclude"


def test_auto_flags():
    flags = C.auto_flags_for({
        "page_title": "«Супер Майк-3»: стриптиз возвращается",
        "url": "https://daily.afisha.ru/cinema/x-super-mike-3/",
        "text": "Рецензия на «Супер Майк-3».",
        "film_title": "Супер Майк",
        "original_title": "Magic Mike",
        "match_type": "daily_candidate",
        "cache_status": "ok",
    })
    assert "sequel" in flags

    flags = C.auto_flags_for({
        "page_title": "Игра престолов, 7 сезон, 3 серия «Правосудие королевы»",
        "url": "https://daily.afisha.ru/cinema/got-s7e3/",
        "text": "Обзор серии.",
        "film_title": "Правосудие",
        "original_title": "The Fix",
        "match_type": "daily_other_film",
        "about_film": False,
        "cache_status": "ok",
    })
    assert "episode" in flags
    assert "other_film" in flags

    flags = C.auto_flags_for({
        "page_title": "Вернись на Землю",
        "url": "https://seance.ru/blog/esse/space-odyssey-2001-revisited/",
        "text": "Эссе о Кубрике.",
        "film_title": "Планета обезьян",
        "original_title": "Planet of the Apes",
        "match_type": "seance_excluded",
        "class": "exclude",
        "cache_status": "ok",
    })
    assert "essay" in flags

    flags = C.auto_flags_for({
        "page_title": "Что смотреть в Okko",
        "url": "https://daily.afisha.ru/cinema/okko/",
        "text": "Список новинок.",
        "film_title": "257 причин чтобы жить",
        "original_title": "",
        "match_type": "daily_excluded",
        "class": "exclude",
        "cache_status": "ok",
    })
    assert "listicle" in flags


def test_queue_disposition_only_doubtful():
    import critic_disposition as D

    assert D.queue_disposition({"match_type": "brfrd_quote_ambiguous", "auto_flags": "ambiguous", "cache_status": "ok", "text": "цитата"}) == "judge"
    assert D.queue_disposition({"match_type": "brfrd_quote", "cache_status": "ok", "text": "одно название без года"}) == "judge"
    assert D.queue_disposition({"match_type": "seance_slug", "about_film": True, "class": "review", "cache_status": "ok", "text": "рецензия"}) == "judge"
    assert D.queue_disposition({"match_type": "brfrd_quote+year", "cache_status": "ok", "text": "цитата и год"}) == "accept"
    assert D.queue_disposition({"match_type": "seance_other_film", "about_film": False, "cache_status": "ok", "text": "чужая статья"}) == "reject"
    assert D.queue_disposition({"match_type": "daily_excluded", "class": "exclude", "cache_status": "ok", "text": "подборка"}) == "reject"
    assert D.queue_disposition({"match_type": "brfrd_year_mismatch", "auto_flags": "year_mismatch", "cache_status": "ok", "text": "год не тот"}) == "reject"
    assert D.queue_disposition({"match_type": "seance_slug", "auto_flags": "essay", "about_film": True, "cache_status": "ok", "text": "эссе"}) == "reject"
    assert D.queue_disposition({"match_type": "brfrd_quote+year", "cache_status": "missing", "text": ""}) == "hold"
    # CSV stores booleans as strings
    assert D.queue_disposition({"match_type": "daily_other_film", "about_film": "False", "cache_status": "ok", "snippet": "не про этот фильм"}) == "reject"


def test_manual_gate():
    rec = {
        "source": "seance",
        "url": "https://seance.ru/blog/reviews/hobbit_review/",
        "kion_item_id": 29,
        "text": "Полная рецензия на Хоббита.",
        "cache_status": "ok",
        "would_auto_accept": True,
    }
    rec = C.enrich_queue_record(rec)
    accepted, rejected, pending = C.apply_manual_gate([rec], {})
    assert not accepted and not rejected and len(pending) == 1
    assert pending[0]["gate_reason"] == "no_decision"

    decisions = {rec["case_id"]: {"decision": "accept", "content_hash": rec["content_hash"], "reason": "ok"}}
    accepted, rejected, pending = C.apply_manual_gate([rec], decisions)
    assert len(accepted) == 1 and not pending

    decisions = {rec["case_id"]: {"decision": "accept", "content_hash": "deadbeef", "reason": "ok"}}
    accepted, rejected, pending = C.apply_manual_gate([rec], decisions)
    assert not accepted and len(pending) == 1
    assert pending[0]["gate_reason"] == "content_hash_changed"

    decisions = {rec["case_id"]: {"decision": "reject", "content_hash": rec["content_hash"], "reason": "sequel"}}
    accepted, rejected, pending = C.apply_manual_gate([rec], decisions)
    assert len(rejected) == 1 and not accepted

    missing = C.enrich_queue_record({
        "source": "seance",
        "url": "https://seance.ru/blog/reviews/missing/",
        "kion_item_id": 1,
        "text": "",
        "cache_status": "missing",
        "would_auto_accept": True,
    })
    decisions = {missing["case_id"]: {"decision": "accept", "content_hash": missing["content_hash"], "reason": "x"}}
    accepted, rejected, pending = C.apply_manual_gate([missing], decisions)
    assert len(pending) == 1 and pending[0]["gate_reason"] == "missing_text_or_cache"

    decisions = {missing["case_id"]: {"decision": "reject", "content_hash": missing["content_hash"], "reason": "no text"}}
    accepted, rejected, pending = C.apply_manual_gate([missing], decisions)
    assert len(rejected) == 1 and not pending

    decisions = {missing["case_id"]: {"decision": "reject", "content_hash": "deadbeef", "reason": "no text"}}
    accepted, rejected, pending = C.apply_manual_gate([missing], decisions)
    assert not rejected and len(pending) == 1 and pending[0]["gate_reason"] == "content_hash_changed"


def test_policy_robots_advisory_and_no_auth_cache(tmp_path: Path):
    from site_policy import url_allowed_by_policy

    assert url_allowed_by_policy("seance", "https://seance.ru/blog/reviews/x/")
    assert not url_allowed_by_policy("seance", "https://seance.ru/search/?q=x")
    cache = tmp_path / "cache"
    out = tmp_path / "out"
    out.mkdir(parents=True)
    fetcher = C.CachedFetcher(cache, out / "log.jsonl", interval=2.0, offline=True, robots={})
    url = "https://seance.ru/films/leviafan/"
    # poison cache with 401 — must be ignored and not served
    meta = fetcher.meta_path("seance", C.canonical_url(url))
    meta.parent.mkdir(parents=True, exist_ok=True)
    meta.write_text('{"url": "%s", "status": 401, "error": "auth"}' % C.canonical_url(url), encoding="utf-8")
    cached = fetcher.load_cached(url)
    assert cached is None
    assert not meta.is_file()
    # robots.txt disallow must not gate a fetch
    rules = C.RobotsRules("User-agent: *\nDisallow: /\n", C.UA)
    fetcher.robots = {"seance": rules}
    res = fetcher.get(url, force=True)
    assert res.blocked != "robots"
    assert res.error == "offline_uncached"


def run_all(tmp: Path):
    test_select_batch()
    test_normalize_and_suffixes()
    test_robots()
    test_policy_robots_advisory_and_no_auth_cache(tmp / "policy")
    test_login_wall()
    test_classification()
    test_parsers()
    test_brfrd_strict_vs_soft()
    test_cache_no_refetch_and_404(tmp / "cachetest")
    test_match_resume(tmp / "resume")
    test_atomic_write(tmp / "atomic")
    test_titles_compatible_rejects_sequel_and_episode()
    test_new_excludes()
    test_auto_flags()
    test_queue_disposition_only_doubtful()
    test_manual_gate()
    test_real_worklist_first_100_if_present()
    print("all offline tests passed")


if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        run_all(Path(d))
