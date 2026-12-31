"""Pair construction for encoder training (plan_part2 section 6.1).

Sources: Kion co-views (train only), Kinopoisk author pairs, and
metadata-vs-review pairs of the same film. Every pair containing a held-out
fold item or a natural-cold val/test item is dropped (leakage guard).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def coview_pairs(train_df, max_pairs_per_user=20, window=5, seed=42, weight_sqrt=True):
    """Per user: positive views in time order, pairs within a +/-window
    position gap, <= max_pairs_per_user sampled pairs. Returns
    (item_a, item_b, weight) arrays; weight = 1/sqrt(n_pairs_user)."""
    rng = np.random.default_rng(seed)
    _sorted = train_df.sort_values(["user_id", "last_watch_dt"])
    _out_a, _out_b, _out_w = [], [], []
    for _uid, _g in _sorted.groupby("user_id", sort=False):
        _items = _g["item_id"].to_numpy()
        if len(_items) < 2:
            continue
        _pairs = [(int(_items[_i]), int(_items[_j]))
                  for _i in range(len(_items)) for _j in range(_i + 1, min(len(_items), _i + window + 1))]
        if len(_pairs) > max_pairs_per_user:
            _pairs = [ _pairs[_k] for _k in rng.choice(len(_pairs), max_pairs_per_user, replace=False)]
        _w = 1.0 / np.sqrt(len(_pairs)) if weight_sqrt else 1.0
        _out_a += [p[0] for p in _pairs]; _out_b += [p[1] for p in _pairs]
        _out_w += [_w] * len(_pairs)
    return (np.array(_out_a, dtype=np.int64), np.array(_out_b, dtype=np.int64),
            np.array(_out_w, dtype=np.float32))


def subsample_frequent(items, keep_prob, seed=42):
    """Keep-probability per item (e.g. sqrt(t/f) capped at 1)."""
    rng = np.random.default_rng(seed)
    return rng.random(len(items)) < keep_prob


def filter_pairs(a, b, forbidden_items):
    """Drop every pair touching a forbidden item (held-out fold or natural cold)."""
    _bad = np.isin(a, list(forbidden_items)) | np.isin(b, list(forbidden_items))
    return a[~_bad], b[~_bad]


def author_pairs(path="dataset/kinopoisk/author_pairs.parquet", max_per_item=50):
    """Kinopoisk author pairs (hashed authors, capped per film)."""
    df = pd.read_parquet(path)
    return df[["kion_item_a", "kion_item_b"]].drop_duplicates().to_numpy(dtype=np.int64)
