"""Leakage / protocol tests (plan_part1.md D1, D8, D10, D11)."""
import numpy as np
import pandas as pd
import pytest

from src import data, models, text


def _synthetic_interactions():
    rng = np.random.default_rng(0)
    dates = pd.date_range("2021-07-01", periods=40, freq="D")
    return pd.DataFrame({
        "user_id": rng.integers(0, 10, 400),
        "item_id": rng.integers(0, 20, 400),
        "last_watch_dt": rng.choice(dates, 400),
        "total_dur": rng.integers(100, 5000, 400),
        "watched_pct": rng.uniform(0, 100, 400),
    })


def test_val_window_disjoint_and_before_test():
    df = _synthetic_interactions()
    splits = data.build_splits(df, val_days=7, test_days=7)
    assert splits["val_start"] < splits["test_start"]
    assert splits["train"]["last_watch_dt"].max() < splits["val_start"]
    assert splits["val"]["last_watch_dt"].min() >= splits["val_start"]
    assert splits["val"]["last_watch_dt"].max() < splits["test_start"]
    assert splits["test"]["last_watch_dt"].min() >= splits["test_start"]
    assert set(splits["train"].index).isdisjoint(splits["test"].index)


def test_cold_twins_not_in_train():
    train = pd.DataFrame({"item_id": [1, 2]})
    eval_df = pd.DataFrame({"item_id": [3, 4, 5]})
    # item 3 is a twin of train item 1 (same canonical); 4, 5 are truly cold
    canon = {1: 100, 3: 100, 4: 200, 5: 300}
    assert data.cold_items(eval_df, train, canon) == {4, 5}
    assert data.cold_items(eval_df, train) == {3, 4, 5}


def test_cache_key_changes_with_text():
    units_a = {1: [("metadata", "title A"), ("review", "good film")]}
    units_b = {1: [("metadata", "title A"), ("review", "changed review")]}
    ka = text.cache_key("m", "units", 128, "", "mean", units_a)
    kb = text.cache_key("m", "units", 128, "", "mean", units_b)
    assert ka != kb
    assert text.cache_key("m", "units", 128, "", "mean", units_a) == ka


def test_ials_matches_brute_force():
    """iALS half-step equals closed-form ALS on a tiny dense matrix."""
    rng = np.random.default_rng(1)
    R = (rng.random((4, 5)) > 0.5).astype(np.float32)
    from scipy import sparse
    R_csr = sparse.csr_matrix(R)
    alpha, reg, f = 10.0, 0.1, 3
    Q = np.random.default_rng(2).normal(size=(5, f)).astype(np.float32)
    R_csr.data = np.full(R_csr.nnz, 1.0 + alpha, dtype=np.float32)
    out = models._als_update(R_csr, __import__("torch").tensor(Q), alpha, reg, "cpu")
    P = np.zeros((4, f), dtype=np.float32)
    for u in range(4):
        A = Q.T @ Q + reg * np.eye(f)
        b = np.zeros(f)
        for i in range(5):
            if R[u, i] > 0:
                A += alpha * np.outer(Q[i], Q[i])
                b += (1 + alpha) * Q[i]
        P[u] = np.linalg.solve(A, b)
    np.testing.assert_allclose(out.numpy(), P, rtol=1e-4, atol=1e-5)


def test_ease_diagonal_zero():
    from scipy import sparse
    rng = np.random.default_rng(3)
    R = sparse.csr_matrix((rng.random((30, 20)) > 0.6).astype(np.float32))
    m = models.EASER(lam=1000.0, device="cpu").fit(R)
    np.testing.assert_array_equal(np.diag(m.B_), np.zeros(20))
