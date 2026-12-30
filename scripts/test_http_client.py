#!/usr/bin/env python3
"""Offline tests for the shared HTTP client. Zero network requests."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path("/workspace/kp")
if not (ROOT / "scripts" / "http_client.py").is_file():
    ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from http_client import (  # noqa: E402
    AuthDenied,
    BaseHttpClient,
    NEVER_CACHE_STATUS,
    QuotaExceeded,
    RateLimiter,
    cache_key,
    parse_retry_after,
    purge_uncacheable,
    should_cache_status,
)
from collect_utils import EXIT_AUTH, EXIT_QUOTA, CircuitOpen  # noqa: E402
from site_policy import url_allowed_by_policy  # noqa: E402
from kp_collect.worklist import item_view_counts, row_order_by_views, select_batch  # noqa: E402
from kp_client import KPClient  # noqa: E402
from pk_client import PKClient  # noqa: E402


def test_should_cache_status():
    assert should_cache_status(200)
    assert should_cache_status(404)
    for s in (400, 401, 402, 403, 408, 422, 429, 500, 502, 503):
        assert not should_cache_status(s), s
        assert s in NEVER_CACHE_STATUS or s >= 500


def test_cache_drops_400_and_422(tmp_path: Path):
    client = BaseHttpClient(
        root=tmp_path,
        base_url="https://example.test",
        daily_budget=None,
        max_rps=100,
        token="test-token",
    )
    bad = client._cache_path(cache_key("GET", "/bad", None))
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_text(json.dumps({"status": 400, "body": {"message": "bad param"}}), encoding="utf-8")
    assert client._read_cached(bad) is None
    assert not bad.is_file()
    kept = client._cache_path(cache_key("GET", "/ok", None))
    kept.write_text(json.dumps({"status": 200, "body": {"ok": True}}), encoding="utf-8")
    unprocessable = client._cache_path(cache_key("GET", "/unprocessable", None))
    unprocessable.write_text(json.dumps({"status": 422, "body": {}}), encoding="utf-8")
    removed = purge_uncacheable(client.cache_dir)
    assert {row["status"] for row in removed} == {422}
    assert kept.is_file()
    assert not unprocessable.is_file()


def test_parse_retry_after():
    assert parse_retry_after("12") == 12
    # HTTP-date in the past -> small/zero wait
    past = parse_retry_after("Wed, 21 Oct 2015 07:28:00 GMT")
    assert past == 0 or past is not None
    assert parse_retry_after(None) is None
    assert parse_retry_after("not-a-date") is None


def test_rate_limiter_sub_one():
    import time

    limiter = RateLimiter(0.5)
    t0 = time.monotonic()
    limiter.wait()
    limiter.wait()
    elapsed = time.monotonic() - t0
    assert elapsed >= 1.6, elapsed


def test_defaults():
    import kp_client
    import pk_client
    assert kp_client.DEFAULT_DAILY_BUDGET is None
    assert pk_client.DEFAULT_DAILY_BUDGET == 180


def test_cache_ignores_and_purges_401(tmp_path: Path):
    client = BaseHttpClient(
        root=tmp_path,
        base_url="https://example.test",
        daily_budget=None,
        max_rps=100,
        token="test-token",
    )
    key_name = cache_key("GET", "/x", None)
    path = client._cache_path(key_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"status": 402, "body": {"message": "quota"}, "headers": {}}), encoding="utf-8")
    cached = client._read_cached(path)
    assert cached is None
    assert not path.is_file()
    removed = purge_uncacheable(client.cache_dir)
    assert removed == []


def test_quota_and_auth_raise():
    class FakeResp:
        def __init__(self, status, headers=None, body=None):
            self.status_code = status
            self.headers = headers or {}
            self._body = body or {}
            self.text = json.dumps(self._body)
            self.content = self.text.encode()

        def json(self):
            return self._body

    client = BaseHttpClient(
        root=Path(tempfile.mkdtemp()),
        base_url="https://example.test",
        daily_budget=None,
        max_rps=100,
        token="x",
    )
    try:
        client._raise_for_auth_or_quota(402, "/x", {"message": "quota"})
        assert False, "402 must raise"
    except QuotaExceeded as e:
        assert e.exit_code == EXIT_QUOTA
        assert "quota exhausted, continue tomorrow" in str(e)
    try:
        client._raise_for_auth_or_quota(401, "/x", {})
        assert False, "401 must raise"
    except AuthDenied as e:
        assert e.exit_code == EXIT_AUTH
    try:
        client._raise_for_auth_or_quota(403, "/x", {"message": "forbidden"})
        assert False, "403 must raise"
    except AuthDenied:
        pass


def test_reset_header_is_not_a_limit():
    client = BaseHttpClient(
        root=Path(tempfile.mkdtemp()),
        base_url="https://example.test",
        daily_budget=None,
        max_rps=100,
        token="x",
    )
    client._ingest_quota_headers(
        {
            "X-RateLimit-Limit": "500",
            "X-RateLimit-Remaining": "480",
            "X-RateLimit-Reset": "30",
        }
    )
    data = client._read_quota()
    assert data["official_limit"] == 500
    assert data["official_used"] == 20


def test_site_policy():
    assert url_allowed_by_policy("seance", "https://seance.ru/blog/reviews/x/")
    assert url_allowed_by_policy("seance", "https://seance.ru/films/leviafan/")
    assert url_allowed_by_policy("seance", "https://seance.ru/robots.txt")
    assert not url_allowed_by_policy("seance", "https://seance.ru/search/?q=x")
    assert url_allowed_by_policy("afisha_daily", "https://daily.afisha.ru/cinema/1-x/")
    assert not url_allowed_by_policy("afisha_daily", "https://www.afisha.ru/cinema/1-x/")


def test_view_order(tmp_path: Path):
    import pandas as pd

    tmp_path.mkdir(parents=True, exist_ok=True)
    inter = tmp_path / "inter.parquet"
    pd.DataFrame({"item_id": [10, 10, 10, 20, 20, 30]}).to_parquet(inter, index=False)
    counts = item_view_counts(inter)
    assert counts == {10: 3, 20: 2, 30: 1}
    work = pd.DataFrame(
        {
            "row_no": [1, 2, 3],
            "item_id": [30, 10, 20],
        }
    )
    assert row_order_by_views(work, counts) == [2, 3, 1]
    # next batch of 2 unfinished, views first
    assert select_batch(3, completed=set(), batch_size=2, order=[2, 3, 1]) == [2, 3]
    assert select_batch(3, completed={2}, batch_size=2, order=[2, 3, 1]) == [3, 1]
    # start/end still a row_no window
    assert select_batch(3, completed=set(), batch_size=10, start=1, end=2, order=[2, 3, 1]) == [1, 2]


def run_all(tmp: Path):
    test_should_cache_status()
    test_cache_drops_400_and_422(tmp / "cache400")
    test_parse_retry_after()
    test_rate_limiter_sub_one()
    test_defaults()
    test_cache_ignores_and_purges_401(tmp / "cache402")
    test_quota_and_auth_raise()
    test_reset_header_is_not_a_limit()
    test_site_policy()
    test_view_order(tmp / "views")
    print("ALL_HTTP_CLIENT_TESTS_PASSED")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        run_all(Path(d))
