"""Data loading, splits, matrices, cold-film protocol.

Split contract (see plan_part1.md D1/D8): the published baseline used
test = last 7 days (> 2021-08-15). The validation window is the 7 days
immediately before the test window, so tuning never touches test and the
test set stays identical to the baseline table.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

MIN_DUR = 300
K = 10
CHUNK = 2000
# Review train boundary from dataset/split_config.json (train = date < val_start).
# Reviews on/after this date must never reach val/test runs (N3).
REVIEW_TRAIN_END = pd.Timestamp("2021-08-06")


def load_interactions(root="dataset"):
    return pd.read_parquet(f"{root}/kion/interactions.parquet")


def load_items(root="dataset"):
    return pd.read_parquet(f"{root}/kion/items.parquet")


def load_texts(root="dataset"):
    return pd.read_parquet(f"{root}/kinopoisk/texts_sample.parquet")


def positive_views(df, min_dur=MIN_DUR):
    return df.loc[df["total_dur"] >= min_dur].copy()


def build_splits(df, val_days=7, test_days=7, min_dur=MIN_DUR):
    """Return dict(train, val, test, val_start, test_start) on positive views."""
    pos = positive_views(df, min_dur)
    test_start = pos["last_watch_dt"].max() - pd.Timedelta(days=test_days)
    val_start = test_start - pd.Timedelta(days=val_days)
    return {
        "train": pos.loc[pos["last_watch_dt"] < val_start],
        "val": pos.loc[(pos["last_watch_dt"] >= val_start)
                       & (pos["last_watch_dt"] < test_start)],
        "test": pos.loc[pos["last_watch_dt"] >= test_start],
        "val_start": val_start,
        "test_start": test_start,
    }


def canonical_map(texts):
    """kion_item_id -> canonical_kp_id, from texts_sample only.

    Only reviewed items are mapped (7,651 of 15,963). items.parquet has no
    canonical column, so twin grouping is possible only where a mapping
    exists; see reports/phase_a.md.
    """
    return (texts.drop_duplicates("kion_item_id")
                 .set_index("kion_item_id")["canonical_kp_id"].to_dict())


def cold_items(eval_df, train_df, canon=None):
    """Items with >=1 positive eval view and zero positive train views.

    With `canon`, an eval item is excluded from the cold set if any twin
    (same canonical_kp_id) appears in train.
    """
    train_items = set(train_df["item_id"].unique())
    cold = set(eval_df["item_id"].unique()) - train_items
    if canon:
        canon_to_items = {}
        for item, c in canon.items():
            canon_to_items.setdefault(c, []).append(item)
        warm_canons = {canon[i] for i in train_items if i in canon}
        cold = {i for i in cold if canon.get(i) not in warm_canons}
    return cold


def build_matrices(train_df, user_ids, item_ids, weighted=True):
    """Binary R and weighted W (watched_pct/100) on the global id grid."""
    u_pos = np.searchsorted(user_ids, train_df["user_id"].to_numpy())
    i_pos = np.searchsorted(item_ids, train_df["item_id"].to_numpy())
    data = np.ones(len(train_df), dtype=np.float32)
    R = sparse.csr_matrix((data, (u_pos, i_pos)), shape=(len(user_ids), len(item_ids)))
    if weighted:
        w = (train_df["watched_pct"].fillna(0).to_numpy() / 100.0).astype(np.float32)
        W = sparse.csr_matrix((w, (u_pos, i_pos)), shape=R.shape)
    else:
        W = R.copy()
    return R, W


def popularity_by_item(train_df, item_ids):
    counts = train_df["item_id"].value_counts()
    return np.array([counts.get(int(i), 0) for i in item_ids], dtype=np.float32)


def build_value_matrix(train_df, user_ids, item_ids, kind):
    """Sparse matrix whose .data holds watched_pct ('pct') or total_dur ('logdur').

    Used as the confidence source for iALS (N1): fitting pct-confidence on a
    binary matrix is a no-op (f = 1/100 everywhere).
    """
    u_pos = np.searchsorted(user_ids, train_df["user_id"].to_numpy())
    i_pos = np.searchsorted(item_ids, train_df["item_id"].to_numpy())
    if kind == "pct":
        data = train_df["watched_pct"].fillna(0).to_numpy().astype(np.float32)
    elif kind == "logdur":
        data = train_df["total_dur"].fillna(0).to_numpy().astype(np.float32)
    else:
        raise ValueError(kind)
    return sparse.csr_matrix((data, (u_pos, i_pos)), shape=(len(user_ids), len(item_ids)))


def time_weighted_matrix(train_df, user_ids, item_ids, tau_cf, use_pct=False,
                         t_ref=None):
    """w = exp(-(T_ref - t)/tau_cf) * (watched_pct/100 if use_pct).

    Binary structure preserved; values carry the recency weight (B2.1).
    """
    if t_ref is None:
        t_ref = train_df["last_watch_dt"].max()
    age_days = (t_ref - train_df["last_watch_dt"]).dt.total_seconds().to_numpy() / 86400.0
    w = np.exp(-age_days / float(tau_cf)).astype(np.float32)
    if use_pct:
        w = w * (train_df["watched_pct"].fillna(0).to_numpy() / 100.0).astype(np.float32)
    u_pos = np.searchsorted(user_ids, train_df["user_id"].to_numpy())
    i_pos = np.searchsorted(item_ids, train_df["item_id"].to_numpy())
    return sparse.csr_matrix((w, (u_pos, i_pos)), shape=(len(user_ids), len(item_ids)))


def item_age(train_df, item_ids, t_ref=None):
    """days_since_first_positive_view per item (B2.4); NaN for unseen items."""
    if t_ref is None:
        t_ref = train_df["last_watch_dt"].max()
    first = train_df.groupby("item_id")["last_watch_dt"].min()
    return np.array([(t_ref - first[i]).days if i in first.index else np.nan
                     for i in item_ids], dtype=np.float32)
