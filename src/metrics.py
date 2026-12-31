"""Vectorized ranking metrics (K=10), hubness and popularity diagnostics."""
from __future__ import annotations

import numpy as np
import pandas as pd


def evaluate_recos(reco, gt_df, K=10, catalog_size=None, popularity=None,
                   return_per_user=False):
    """Recall@K, MAP@K, NDCG@K, Coverage@K, Novelty@K (vectorized).

    With return_per_user=True returns (metrics, per_user_df) where
    per_user_df has one row per evaluated user (Recall@K, MAP@K, NDCG@K,
    gt_n, hits_sum) for paired bootstrap CIs and slices (N6).
    """
    reco = reco[reco["rank"] <= K]
    gt_sizes = gt_df.groupby("user_id")["item_id"].size().rename("gt_n")
    merged = reco.merge(
        gt_df[["user_id", "item_id"]].drop_duplicates().assign(hit=1),
        on=["user_id", "item_id"], how="left",
    ).fillna({"hit": 0})
    merged = merged.sort_values(["user_id", "rank"])
    g = merged.groupby("user_id", sort=False)
    cum_hits = g["hit"].cumsum()
    ap_num = (cum_hits / merged["rank"] * merged["hit"]).groupby(merged["user_id"]).sum()
    dcg = (merged["hit"] / np.log2(merged["rank"] + 1)).groupby(merged["user_id"]).sum()
    per_user = g.size().rename("n_reco").to_frame().join(gt_sizes)
    per_user = per_user.join(ap_num.rename("ap_num")).join(dcg.rename("dcg"))
    per_user = per_user.join(g["hit"].sum().rename("hits_sum"))
    per_user = per_user.dropna(subset=["gt_n"])
    per_user["Recall@K"] = per_user["hits_sum"] / per_user["gt_n"]
    per_user["MAP@K"] = per_user["ap_num"] / per_user["gt_n"]
    idcg = {m: float(np.sum(1.0 / np.log2(np.arange(2, min(K, m) + 2))))
            for m in per_user["gt_n"].unique()}
    per_user["NDCG@K"] = per_user["dcg"] / per_user["gt_n"].map(idcg).replace(0, np.nan)
    coverage = reco["item_id"].nunique() / catalog_size if catalog_size else np.nan
    if popularity is not None:
        novelty = float(reco["item_id"].map(
            lambda i: 1.0 / np.log2(2.0 + popularity.get(int(i), 0))).mean())
    else:
        novelty = np.nan
    metrics = {
        "Recall@K": float(per_user["Recall@K"].mean()),
        "MAP@K": float(per_user["MAP@K"].mean()),
        "NDCG@K": float(per_user["NDCG@K"].mean()),
        "Coverage@K": float(coverage),
        "Novelty@K": novelty,
        "n_users": len(per_user),
    }
    if return_per_user:
        return metrics, per_user.reset_index().rename(columns={"index": "user_id"})
    return metrics


def paired_bootstrap(a, b, metric="Recall@K", n=1000, seed=42):
    """95% CI for mean(a) - mean(b) over paired users (per-user frames).

    a and b must be per-user frames from evaluate_recos(return_per_user=True),
    indexed/aligned on user_id. Returns (diff, lo, hi).
    """
    _a = a.set_index("user_id")[metric]
    _b = b.set_index("user_id")[metric]
    _idx = _a.index.intersection(_b.index)
    x = _a.loc[_idx].to_numpy(dtype=float)
    y = _b.loc[_idx].to_numpy(dtype=float)
    _rng = np.random.default_rng(seed)
    _idx_boot = _rng.integers(0, len(x), size=(n, len(x)))
    diffs = (x[_idx_boot] - y[_idx_boot]).mean(axis=1)
    return float((x - y).mean()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def slice_metrics(per_user, slices):
    """Group per-user metrics by named slice columns present in the frame.

    `slices` maps column -> list of (label, predicate). Returns a DataFrame
    with n_users and mean Recall/MAP/NDCG per slice.
    """
    rows = []
    for col, groups in slices.items():
        if col not in per_user.columns:
            continue
        for label, pred in groups:
            _sub = per_user[pred(per_user[col])]
            if len(_sub):
                rows.append({"slice": col, "group": label, "n_users": len(_sub),
                             "Recall@K": float(_sub["Recall@K"].mean()),
                             "MAP@K": float(_sub["MAP@K"].mean()),
                             "NDCG@K": float(_sub["NDCG@K"].mean())})
    return pd.DataFrame(rows)


def hubness_skew(reco, K=10):
    """Skewness of the k-occurrence distribution (times an item is recommended)."""
    from scipy import stats
    counts = reco[reco["rank"] <= K]["item_id"].value_counts()
    if len(counts) < 3:
        return float("nan")
    return float(stats.skew(counts.to_numpy(dtype=float)))


def popularity_decile_shares(reco, popularity_by_item, item_ids, K=10, top=3):
    """Share of top-K recommendations falling in the top-`top` popularity deciles."""
    pop = np.asarray(popularity_by_item)
    order = np.argsort(-pop, kind="stable")
    thresholds = [set(order[: len(order) // 10 * d].tolist()) for d in range(1, top + 1)]
    reco_pos = np.searchsorted(item_ids, reco[reco["rank"] <= K]["item_id"].to_numpy())
    return {f"top{d}": float(np.isin(reco_pos, list(t)).mean()) if len(reco_pos) else 0.0
            for d, t in enumerate(thresholds, 1)}
