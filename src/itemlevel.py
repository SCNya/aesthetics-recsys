"""Item-level retrieval harness (plan_part2 section 4.1).

Universe U = items with >= MIN_SUPPORT positive train views. For held-out
fold F, interaction-based models are fitted with F's columns zeroed; the
held-out films' interactions are used ONLY to compute LIFT / COS labels.
Metrics are per held-out item so bootstrap is over items.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

MIN_SUPPORT = 30


def universe(R, min_support=MIN_SUPPORT):
    """Positions (columns of R) with >= min_support positive train views."""
    return np.nonzero(np.asarray(R.sum(axis=0)).ravel() >= min_support)[0]


def make_folds(universe_pos, has_reviews, pop, n_folds=5, seed=0):
    """Stratified 5-fold split over universe positions.

    Stratification: (has_reviews x popularity tercile). Returns list of
    arrays of universe *indices* (positions into the universe array).
    """
    rng = np.random.default_rng(seed)
    _pop_u = np.asarray(pop)[universe_pos]
    _terc = np.digitize(_pop_u, np.percentile(_pop_u, [33.3, 66.7]))
    folds = [[] for _ in range(n_folds)]
    for _key in sorted(set(zip(has_reviews[universe_pos].astype(int), _terc))):
        _idx = np.array([i for i, _k in enumerate(zip(has_reviews[universe_pos].astype(int), _terc))
                         if _k == _key])
        rng.shuffle(_idx)
        for _j, _i in enumerate(_idx):
            folds[_j % n_folds].append(int(_i))
    return [np.array(f, dtype=int) for f in folds]


def labels_for_fold(R, universe_pos, fold_universe_idx, topn=20, min_co=5):
    """LIFT and COS labels for held-out items, candidates = U \\ F.

    Returns {item_position_in_R: {"LIFT": [positions], "COS": [positions]}}.
    """
    _held = universe_pos[fold_universe_idx]
    _cand = np.setdiff1d(universe_pos, _held, assume_unique=True)
    # Sparse co-occurrence only (never densify the user x candidate block).
    # R is binary, so column norm = sqrt(popularity).
    _co = np.asarray((R[:, _held].T @ R[:, _cand]).todense(), dtype=np.float32)
    _pop = np.asarray(R.sum(axis=0)).ravel().astype(np.float32)
    _N = float(R.shape[0])
    _sqrt_pop = np.sqrt(np.maximum(_pop, 1.0))
    out = {}
    for _r, _h in enumerate(_held):
        _mask = _co[_r] >= min_co
        _lift = np.full(_co.shape[1], -np.inf, dtype=np.float32)
        _lift[_mask] = np.log((_co[_r, _mask] * _N) / (_pop[_h] * _pop[_cand[_mask]] + 1e-9))
        _cos = _co[_r] / (_sqrt_pop[_h] * _sqrt_pop[_cand] + 1e-9)
        out[int(_h)] = {
            "LIFT": _cand[np.argsort(-np.where(np.isfinite(_lift), _lift, -np.inf))[:topn]].tolist(),
            "COS": _cand[np.argsort(-_cos)[:topn]].tolist(),
        }
    return out


def ppmi_svd(R, dim=128, alpha=0.75):
    """PPMI-SVD item embeddings (rows = item positions).

    Dense co-occurrence is assembled on the GPU from the sparse COO
    (a 15963^2 float32 dense on CPU OOMs under memory pressure).
    """
    import torch
    _co = (R.T @ R).tocoo()
    _pop = np.asarray(R.sum(axis=0)).ravel().astype(np.float32)
    _N = float(R.shape[0])
    if torch.cuda.is_available():
        _t = torch.zeros((_co.shape[0], _co.shape[1]), device="cuda", dtype=torch.float32)
        _t[torch.tensor(_co.row, device="cuda"), torch.tensor(_co.col, device="cuda")] = \
            torch.tensor(_co.data, device="cuda", dtype=torch.float32)
        _p = torch.tensor(_pop, device="cuda")
        _pmi = torch.log((_t * _N + 1e-9) / (torch.outer(_p, _p) + 1e-9))
        _ppmi = torch.clamp(_pmi, min=0.0) ** alpha
        _u, _s, _vt = torch.linalg.svd(_ppmi, full_matrices=False)
        return (_u[:, :dim].cpu().numpy() * np.sqrt(_s[:dim].cpu().numpy())).astype(np.float32)
    _co_d = np.asarray(_co.toarray(), dtype=np.float32)
    _pmi = np.log((_co_d * _N + 1e-9) / (np.outer(_pop, _pop) + 1e-9))
    _ppmi = np.maximum(_pmi, 0.0) ** alpha
    _u, _s, _vt = np.linalg.svd(_ppmi, full_matrices=False)
    return (_u[:, :dim] * np.sqrt(_s[:dim])).astype(np.float32)


def item_metrics(reco_pos, labels, K=10, R20=20):
    """Per-item metrics: HitRate@K, Recall@R20, NDCG@R20, MRR.

    reco_pos: {item_position: [recommended positions in rank order]}.
    labels: {item_position: {"LIFT": [...], "COS": [...]}}.
    Returns per-item DataFrame (one row per held-out item x label type).
    """
    rows = []
    for _h, _labs in labels.items():
        for _lab, _gt in _labs.items():
            _gt_set = set(_gt)
            _rec = reco_pos.get(_h, [])
            _hits = [1 if _x in _gt_set else 0 for _x in _rec[:R20]]
            _dcg = sum(_h_ / np.log2(_r + 2) for _r, _h_ in enumerate(_hits) if _h_)
            _idcg = sum(1.0 / np.log2(_r + 2) for _r in range(min(R20, len(_gt_set))))
            _first = next((_r + 1 for _r, _h_ in enumerate(_hits) if _h_), None)
            rows.append({"item": _h, "label": _lab,
                         f"HitRate@{K}": float(any(_hits[:K])),
                         f"Recall@{R20}": float(sum(_hits) / max(len(_gt_set), 1)),
                         f"NDCG@{R20}": float(_dcg / _idcg) if _idcg else 0.0,
                         "MRR": float(1.0 / _first) if _first else 0.0})
    return pd.DataFrame(rows)


def summarise_item_metrics(per_item):
    return per_item.groupby("label").agg(
        n_items=("item", "count"), HitRate10=("HitRate@10", "mean"),
        Recall20=("Recall@20", "mean"), NDCG20=("NDCG@20", "mean"),
        MRR=("MRR", "mean")).reset_index()
