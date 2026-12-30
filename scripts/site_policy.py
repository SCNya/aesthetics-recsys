"""Our own access policy for critic sites.

robots.txt is fetched with a TTL and logged as an advisory only. It does
not gate fetches, and a robots fetch failure (5xx, timeout, empty body)
is never treated as allow-all or as a block. What we actually request is
controlled by the allowlists and per-site rates below.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Optional
from urllib.parse import urlparse

ROBOTS_TTL = timedelta(hours=24)

# Descriptive UA: who we are and that this is personal non-commercial research.
DEFAULT_USER_AGENT = (
    "AestheticsRecsysCollector/1.0 "
    "(personal non-commercial film-dataset research; "
    "Russian critic review collection for a private recsys/NLP dataset)"
)


@dataclass(frozen=True)
class SitePolicy:
    name: str
    hosts: tuple[str, ...]
    # Regexes matched against the URL path (and query if needed).
    allow_path: tuple[re.Pattern, ...]
    min_interval_sec: float
    notes: str = ""

    def allows_url(self, url: str) -> bool:
        p = urlparse(url)
        host = (p.netloc or "").lower().split("@")[-1]
        if host.startswith("www."):
            host = host[4:]
        if host not in self.hosts:
            return False
        path = p.path or "/"
        if p.query:
            path = path + "?" + p.query
        return any(rx.search(path) for rx in self.allow_path)


SEANCE = SitePolicy(
    name="seance",
    hosts=("seance.ru",),
    allow_path=(
        re.compile(r"^/robots\.txt$", re.I),
        re.compile(r"^/sitemap.*\.xml$", re.I),
        re.compile(r"^/films/", re.I),
        re.compile(r"^/blog/", re.I),
        re.compile(r"^/articles/", re.I),
        re.compile(r"^/n/", re.I),
        re.compile(r"^/tags/", re.I),
    ),
    min_interval_sec=2.5,
    notes="Film cards, review articles, indexes and sitemaps only.",
)

AFISHA_DAILY = SitePolicy(
    name="afisha_daily",
    hosts=("daily.afisha.ru",),
    allow_path=(
        re.compile(r"^/robots\.txt$", re.I),
        re.compile(r"^/sitemap.*\.xml$", re.I),
        re.compile(r"^/cinema/", re.I),
        re.compile(r"^/article/", re.I),
    ),
    min_interval_sec=2.5,
    notes="Rubric «Кино» and sitemaps; never www.afisha.ru.",
)

POLICIES: dict[str, SitePolicy] = {SEANCE.name: SEANCE, AFISHA_DAILY.name: AFISHA_DAILY}


def policy_for(site: str) -> Optional[SitePolicy]:
    return POLICIES.get(site)


def url_allowed_by_policy(site: str, url: str) -> bool:
    pol = policy_for(site)
    if pol is None:
        return False
    return pol.allows_url(url)
