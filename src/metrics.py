"""Vectorized ranking metrics (K=10), hubness and popularity diagnostics."""
from __future__ import annotations

import numpy as np
import pandas as pd


def evaluate_recos(reco, gt_df, K=10, catalog_size=None, popularity=None):
    """Recall@K, MAP@K, NDCG@K, Coverage@K, Novelty@K (vectorized)."""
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
    return {
        "Recall@K": float(per_user["Recall@K"].mean()),
        "MAP@K": float(per_user["MAP@K"].mean()),
        "NDCG@K": float(per_user["NDCG@K"].mean()),
        "Coverage@K": float(coverage),
        "Novelty@K": novelty,
        "n_users": len(per_user),
    }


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
