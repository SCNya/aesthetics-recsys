"""Candidate-generation models: Popular, ItemKNN, iALS, EASE^R, content.

All `recommend` methods return a long frame
(user_id, item_id, score, rank) with `rank <= K`, excluding items the
user viewed in train (viewed_csr rows aligned with eval users).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from scipy import sparse

from src.data import CHUNK, K


def score_chunks_to_reco(score_matrix, user_ids_chunk, viewed_csr, item_ids, k=K):
    scores = np.asarray(score_matrix, dtype=np.float32).copy()
    scores[viewed_csr.toarray() > 0] = -np.inf
    n_take = min(k, scores.shape[1])
    part = np.argpartition(-scores, n_take - 1, axis=1)[:, :n_take]
    rows = np.arange(scores.shape[0])[:, None]
    cand = scores[rows, part]
    local = np.argsort(-cand, axis=1)
    item_pos = np.take_along_axis(part, local, axis=1)
    frame = pd.DataFrame({
        "user_id": np.repeat(user_ids_chunk, n_take),
        "item_id": item_ids[item_pos.ravel()],
        "score": np.take_along_axis(cand, local, axis=1).ravel(),
        "rank": np.tile(np.arange(1, n_take + 1), scores.shape[0]),
    })
    return frame[frame["score"] > -np.inf].reset_index(drop=True)


def recommend_from_scores(score_fn, eval_users, viewed_csr, item_ids, k=K):
    """score_fn(chunk_user_positions) -> (n_chunk, n_items) dense scores."""
    parts = []
    for start in range(0, len(eval_users), CHUNK):
        end = min(start + CHUNK, len(eval_users))
        scores = score_fn(start, end)
        parts.append(score_chunks_to_reco(scores, eval_users[start:end],
                                          viewed_csr[start:end], item_ids, k=k))
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------- Popular
class Popular:
    """All-time, time-decayed (tau) or last-N-days popularity."""

    def __init__(self, mode="all", tau=7.0, last_days=None):
        self.mode, self.tau, self.last_days = mode, tau, last_days

    def fit(self, train_df, item_ids):
        if self.mode == "all":
            counts = train_df["item_id"].value_counts()
            self.scores = np.array([counts.get(int(i), 0.0) for i in item_ids], dtype=np.float32)
        elif self.mode == "decay":
            t_ref = train_df["last_watch_dt"].max()
            w = np.exp(-(t_ref - train_df["last_watch_dt"]).dt.total_seconds()
                       / (86400.0 * self.tau))
            agg = pd.Series(w.values).groupby(train_df["item_id"].to_numpy()).sum()
            self.scores = np.array([agg.get(int(i), 0.0) for i in item_ids], dtype=np.float32)
        elif self.mode == "last_days":
            t0 = train_df["last_watch_dt"].max() - pd.Timedelta(days=self.last_days)
            counts = train_df.loc[train_df["last_watch_dt"] >= t0, "item_id"].value_counts()
            self.scores = np.array([counts.get(int(i), 0.0) for i in item_ids], dtype=np.float32)
        else:
            raise ValueError(self.mode)
        return self

    def recommend(self, eval_users, viewed_csr, item_ids, k=K):
        return recommend_from_scores(
            lambda s, e: np.tile(self.scores, (e - s, 1)), eval_users, viewed_csr, item_ids, k=k)


# ---------------------------------------------------------------- ItemKNN
class ItemKNN:
    """Cosine / asymmetric-cosine item similarity, vectorized top-k (torch)."""

    def __init__(self, neighbors=100, asym=0.5, shrinkage=0.0, device="cuda"):
        self.neighbors, self.asym, self.shrinkage, self.device = neighbors, asym, shrinkage, device

    def fit(self, R, popularity):
        co = (R.T @ R).tocsr().astype(np.float32)
        pop = np.maximum(np.asarray(popularity, dtype=np.float32), 1e-6)
        coo = co.tocoo()
        co.data = (co.data / ((pop ** self.asym)[coo.row]
                              * (pop ** (1 - self.asym))[coo.col] + self.shrinkage)).astype(np.float32)
        co.setdiag(0.0)
        co.eliminate_zeros()
        if self.neighbors and self.neighbors < co.shape[0]:
            # Block-wise top-k: densifying the whole 15963x15963 matrix
            # (972 MiB) OOMs the 16 GiB kernel once other arrays are held.
            _rows, _vals, _cols = [], [], []
            for _s in range(0, co.shape[0], 512):
                _blk = torch.tensor(co[_s:_s + 512].toarray(), device=self.device)
                _v, _idx = torch.topk(_blk, min(self.neighbors, _blk.shape[1]), dim=1)
                _rows.append((torch.arange(_blk.shape[0], device=self.device) + _s)[:, None]
                             .expand(-1, _idx.shape[1]))
                _cols.append(_idx)
                _vals.append(_v)
            _rows = torch.cat(_rows).cpu().numpy()
            _cols = torch.cat(_cols).cpu().numpy()
            _vals = torch.cat(_vals).cpu().numpy().astype(np.float32)
            _keep = _vals > 0
            co = sparse.csr_matrix((_vals[_keep], (_rows[_keep], _cols[_keep])),
                                   shape=co.shape)
        self.sim_ = co
        return self

    def recommend(self, eval_users, viewed_csr, item_ids, R_eval, k=K):
        def score_fn(s, e):
            return (R_eval[s:e] @ self.sim_.T).toarray()
        return recommend_from_scores(score_fn, eval_users, viewed_csr, item_ids, k=k)


# ---------------------------------------------------------------- iALS
def _als_update(R_csr, other, alpha, reg, device, chunk=4096, edge_chunk=None,
                reg_scaled=False):
    # Edge batch tensor is (n_edges, f, f): cap its memory at ~200 MB.
    if edge_chunk is None:
        edge_chunk = max(1024, min(100_000, int(2e8 // max(other.shape[1], 1) ** 2)))
    """Half-step. Confidence c lives in R_csr.data (c = 1 + alpha*f).
    A uses (c-1) * q q^T, b uses c * q. Transposing R_csr permutes .data
    correctly, so the item half-step needs no separate confidence array.
    reg_scaled: per-row reg * nnz_row / mean_nnz (dense rows regularised more)."""
    n_rows, f = R_csr.shape[0], other.shape[1]
    out = torch.zeros(n_rows, f, device=device, dtype=torch.float32)
    eye = torch.eye(f, device=device, dtype=torch.float32)
    base = other.T @ other + reg * eye
    indptr, indices = R_csr.indptr, R_csr.indices
    if reg_scaled:
        _nnz = np.diff(indptr).astype(np.float32)
        _mean = _nnz.mean() or 1.0
        reg_vec = torch.tensor(reg * _nnz / _mean, device=device, dtype=torch.float32)
    else:
        reg_vec = None
    for start in range(0, n_rows, chunk):
        end = min(start + chunk, n_rows)
        n_c = end - start
        A = base.repeat(n_c, 1, 1)
        if reg_vec is not None:
            A += (reg_vec[start:end, None, None] - reg) * eye.unsqueeze(0)
        b = torch.zeros(n_c, f, device=device, dtype=torch.float32)
        owners = np.repeat(np.arange(n_c), np.diff(indptr[start:end + 1]))
        idx = indices[indptr[start]:indptr[end]]
        conf = R_csr.data[indptr[start]:indptr[end]].astype(np.float32)
        for e0 in range(0, len(idx), edge_chunk):
            e_idx = torch.tensor(idx[e0:e0 + edge_chunk], device=device)
            owners_t = torch.tensor(owners[e0:e0 + edge_chunk], device=device)
            c_t = torch.tensor(conf[e0:e0 + edge_chunk], device=device, dtype=torch.float32)
            q = other[e_idx]
            A.index_add_(0, owners_t, (c_t - 1.0).unsqueeze(1).unsqueeze(2) * (q.unsqueeze(1) * q.unsqueeze(2)))
            b.index_add_(0, owners_t, c_t.unsqueeze(1) * q)
        out[start:end] = torch.linalg.solve(A, b.unsqueeze(-1)).squeeze(-1)
    return out


def fit_ials(R_csr, factors=64, alpha=10.0, reg=0.1, iterations=12,
             confidence="binary", reg_scaled=False, seed=42, device="cuda"):
    """iALS with corrected b = (1+alpha*f) * sum q. confidence: binary | pct | logdur."""
    R_bin = R_csr.tocsr().copy()
    if confidence == "binary":
        R_bin.data = np.full(R_bin.nnz, 1.0 + alpha, dtype=np.float32)
    elif confidence in ("pct", "logdur"):
        vals = R_csr.data.astype(np.float32)
        f = vals / 100.0 if confidence == "pct" else np.log1p(np.maximum(vals, 0.0)) / np.log1p(100.0)
        R_bin.data = (1.0 + alpha * f).astype(np.float32)
    else:
        raise ValueError(confidence)
    R_bin_T = R_bin.T.tocsr()
    torch.manual_seed(seed)
    Q = torch.randn(R_bin.shape[1], factors, device=device, dtype=torch.float32) / np.sqrt(factors)
    P = torch.zeros(R_bin.shape[0], factors, device=device, dtype=torch.float32)
    for it in range(iterations):
        P = _als_update(R_bin, Q, alpha, reg, device, reg_scaled=reg_scaled)
        Q = _als_update(R_bin_T, P, alpha, reg, device, reg_scaled=reg_scaled)
        print(f"iALS iter {it + 1}/{iterations}", flush=True)
    return P, Q


class IALSModel:
    def __init__(self, **fit_kwargs):
        self.fit_kwargs = fit_kwargs

    def fit(self, R, item_ids, user_ids):
        self.P_, self.Q_ = fit_ials(R, **self.fit_kwargs)
        self.user_ids_, self.item_ids_ = user_ids, item_ids
        return self

    def recommend(self, eval_users, viewed_csr, item_ids, k=K):
        pos = np.searchsorted(self.user_ids_, eval_users)
        def score_fn(s, e):
            return (self.P_[pos[s:e]].to("cpu").numpy().astype(np.float32)
                    @ self.Q_.to("cpu").numpy().T.astype(np.float32))
        return recommend_from_scores(score_fn, eval_users, viewed_csr, item_ids, k=k)


# ---------------------------------------------------------------- EASE^R
class EASER:
    def __init__(self, lam=1000.0, device="cuda"):
        self.lam, self.device = lam, device

    def fit(self, R):
        RtR = torch.tensor((R.T @ R).toarray(), dtype=torch.float32, device=self.device)
        G = RtR + self.lam * torch.eye(R.shape[1], device=self.device)
        P = torch.linalg.solve(G, torch.eye(R.shape[1], device=self.device))
        B = -P / P.diag()[:, None]
        B.fill_diagonal_(0.0)
        self.B_ = B.to("cpu").numpy().astype(np.float32)
        return self

    def recommend(self, eval_users, viewed_csr, item_ids, R_eval, k=K):
        return recommend_from_scores(
            lambda s, e: np.asarray(R_eval[s:e] @ self.B_, dtype=np.float32),
            eval_users, viewed_csr, item_ids, k=k)


# ---------------------------------------------------------------- Blend
class PopularBlend:
    """score = z(cf_score) + beta * z(pop_decay) over the CF model's top-N
    candidates per user (B2.3). Supports ItemKNN and EASER (both score via
    R_eval @ sim)."""

    def __init__(self, cf_model, pop_scores, beta=0.5, top_n=200):
        self.cf, self.pop, self.beta, self.top_n = cf_model, np.asarray(pop_scores, dtype=np.float32), beta, top_n

    def recommend(self, eval_users, viewed_csr, item_ids, R_eval, k=K):
        def score_fn(s, e):
            _m = R_eval[s:e] @ (self.cf.sim_.T if hasattr(self.cf, "sim_") else self.cf.B_)
            _cf = _m.toarray() if hasattr(_m, "toarray") else np.asarray(_m, dtype=np.float32)
            _cf = np.asarray(_cf, dtype=np.float32)
            _out = np.full(_cf.shape, -np.inf, dtype=np.float32)
            _n = min(self.top_n, _cf.shape[1])
            _top = np.argpartition(-_cf, _n - 1, axis=1)[:, :_n]
            _rows = np.arange(_cf.shape[0])[:, None]
            _cf_top = _cf[_rows, _top]
            _pop_top = self.pop[_top]
            _z_cf = (_cf_top - _cf_top.mean(axis=1, keepdims=True)) / (_cf_top.std(axis=1, keepdims=True) + 1e-9)
            _z_pop = (_pop_top - _pop_top.mean(axis=1, keepdims=True)) / (_pop_top.std(axis=1, keepdims=True) + 1e-9)
            _out[_rows, _top] = _z_cf + self.beta * _z_pop
            return _out
        return recommend_from_scores(score_fn, eval_users, viewed_csr, item_ids, k=k)


# ---------------------------------------------------------------- Content
class TransformerContent:
    """Profile scoring over item embeddings: mean | max | sum, optional centering."""

    def __init__(self, mode="mean", center=False):
        self.mode, self.center = mode, center

    def fit(self, embeddings, R, popularity, center_from_pop=None):
        self.emb_ = np.asarray(embeddings, dtype=np.float32).copy()
        if self.center:
            mask = popularity >= (np.sort(popularity)[int(0.8 * len(popularity))]
                                  if center_from_pop is None else center_from_pop)
            self.center_vec_ = self.emb_[mask].mean(axis=0, keepdims=True)
            self.emb_ = self.emb_ - self.center_vec_
            norms = np.linalg.norm(self.emb_, axis=1, keepdims=True)
            self.emb_ = self.emb_ / np.maximum(norms, 1e-9)
        if self.mode == "max":
            self.sims_ = self.emb_ @ self.emb_.T
        return self

    def recommend(self, eval_users, viewed_csr, item_ids, W_eval, k=K):
        def score_fn(s, e):
            W = W_eval[s:e].toarray()
            if self.mode == "mean":
                prof = W @ self.emb_
                prof = prof / np.maximum(np.linalg.norm(prof, axis=1, keepdims=True), 1e-9)
                return prof @ self.emb_.T
            if self.mode == "sum":
                return (W @ self.emb_) @ self.emb_.T
            if self.mode == "max":
                # max over viewed items of per-item cosine similarity
                viewed = (W > 0)
                out = np.full((W.shape[0], self.sims_.shape[1]), -np.inf,
                              dtype=np.float32)
                for r in range(W.shape[0]):
                    if viewed[r].any():
                        out[r] = np.max(self.sims_[viewed[r]], axis=0)
                return out
            raise ValueError(self.mode)
        return recommend_from_scores(score_fn, eval_users, viewed_csr, item_ids, k=k)
