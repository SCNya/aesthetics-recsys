"""Content baselines for val (A2.4): TF-IDF and BM25 on metadata / metadata
+ reviews, genre-profile Jaccard, random. Same recommend() contract as the
other models so log_eval applies unchanged."""
from __future__ import annotations

import math
import re
import unicodedata

import numpy as np
import pandas as pd
from scipy import sparse

from src import text as textmod
from src.data import K
from src.models import recommend_from_scores


def _clean(s):
    return textmod._clean(s)


def metadata_doc(row):
    return ". ".join(x for x in [_clean(row.get("title")), _clean(row.get("genres")),
                                 _clean(row.get("description")), _clean(row.get("keywords"))] if x)


def _tokenize(text):
    text = unicodedata.normalize("NFKC", str(text)).lower()
    return re.findall(r"[^\W\d_]{2,}", text, flags=re.UNICODE)


def _review_texts_by_item(texts, seed=42, max_reviews=8):
    """Same guard as build_units: train split only, date < review boundary."""
    from src.data import REVIEW_TRAIN_END
    rev = texts[texts["sentiment"] == "POSITIVE"].copy()
    if "split" in rev.columns:
        rev = rev[rev["split"] == "train"]
    if "date" in rev.columns:
        rev = rev[pd.to_datetime(rev["date"], errors="coerce") < REVIEW_TRAIN_END]
    col = "text_masked" if "text_masked" in rev.columns else "text"
    rng = np.random.default_rng(seed)
    out = {}
    for item_id, group in rev.groupby("kion_item_id"):
        _picked = group.sample(n=min(max_reviews, len(group)),
                               random_state=int(rng.integers(1 << 31)))
        out[int(item_id)] = ". ".join(_clean(t) for t in _picked[col] if _clean(t))
    return out


class _ProfileScorer:
    """score = cosine(W-weighted mean of history vectors, candidate vector).
    GPU path: dense M on CUDA, W chunks as torch.sparse_csr; CPU fallback
    uses scipy sparse products."""

    def _to_torch_sparse(self, csr):
        import torch
        return torch.sparse_csr_tensor(
            torch.tensor(csr.indptr, dtype=torch.int64),
            torch.tensor(csr.indices, dtype=torch.int64),
            torch.tensor(csr.data, dtype=torch.float32),
            size=csr.shape).to(self.device_)

    def _score_fn_factory(self, M, W_eval):
        import torch
        if self.device_ == "cuda":
            _M_gpu = torch.tensor(M.toarray(), dtype=torch.float32, device="cuda")
            def score_fn(s, e):
                _W_gpu = self._to_torch_sparse(W_eval[s:e])
                _prof = torch.sparse.mm(_W_gpu, _M_gpu)
                _prof = _prof / _prof.norm(dim=1, keepdim=True).clamp_min(1e-9)
                return (_prof @ _M_gpu.T).cpu().numpy().astype(np.float32)
            return score_fn
        def score_fn(s, e):
            _prof = (W_eval[s:e] @ M).toarray()  # sparse @ sparse stays sparse
            _prof = _prof / np.maximum(np.linalg.norm(_prof, axis=1, keepdims=True), 1e-9)
            return np.asarray(_prof @ M.T, dtype=np.float32)  # dense @ sparse
        return score_fn

    def recommend(self, eval_users, viewed_csr, item_ids, W_eval, k=K):
        import torch
        self.device_ = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device_ == "cuda" and self.M_.nnz > 0:
            # BM25 vocab can exceed comfortable dense VRAM; fall back if > 6 GB.
            if self.M_.shape[0] * self.M_.shape[1] * 4 > 6 * 1024**3:
                self.device_ = "cpu"
        return recommend_from_scores(self._score_fn_factory(self.M_, W_eval),
                                     eval_users, viewed_csr, item_ids, k=k)


class TFIDFContent(_ProfileScorer):
    def __init__(self, source="metadata", max_features=20000, sublinear=True):
        self.source, self.max_features, self.sublinear = source, max_features, sublinear

    def fit(self, items, item_ids, texts=None):
        from sklearn.feature_extraction.text import TfidfVectorizer
        _rev = _review_texts_by_item(texts) if (self.source == "meta_reviews" and texts is not None) else {}
        _by_id = items.set_index("item_id")
        docs = []
        for _iid in item_ids:
            _doc = metadata_doc(_by_id.loc[_iid]) if _iid in _by_id.index else ""
            if self.source == "meta_reviews":
                _doc = (_doc + ". " + _rev.get(int(_iid), "")).strip()
            docs.append(_doc)
        vec = TfidfVectorizer(max_features=self.max_features, sublinear_tf=self.sublinear,
                              lowercase=True, token_pattern=r"[^\W\d_]{2,}")
        self.M_ = vec.fit_transform(docs).astype(np.float32)
        return self


class BM25Content(_ProfileScorer):
    """Classic BM25 (k1=1.2, b=0.75) doc matrix; profile scoring as TF-IDF."""

    def __init__(self, source="metadata", k1=1.2, b=0.75, min_df=2):
        self.source, self.k1, self.b, self.min_df = source, k1, b, min_df

    def fit(self, items, item_ids, texts=None):
        _rev = _review_texts_by_item(texts) if (self.source == "meta_reviews" and texts is not None) else {}
        _items_by_id = items.set_index("item_id")
        docs = []
        for _iid in item_ids:
            _doc = metadata_doc(_items_by_id.loc[_iid]) if _iid in _items_by_id.index else ""
            if self.source == "meta_reviews":
                _doc = (_doc + ". " + _rev.get(int(_iid), "")).strip()
            docs.append(_doc)
        tokenized = [_tokenize(d) for d in docs]
        _avgdl = float(np.mean([max(len(t), 1) for t in tokenized])) if tokenized else 1.0
        _df = pd.Series([t for toks in tokenized for t in set(toks)]).value_counts()
        _terms = [t for t in _df.index if _df[t] >= self.min_df]
        _term_id = {t: i for i, t in enumerate(_terms)}
        _N = len(docs)
        from collections import Counter
        _rows, _cols, _vals = [], [], []
        for _r, _toks in enumerate(tokenized):
            _dl = max(len(_toks), 1)
            for _t, _cnt in Counter(_toks).items():
                _j = _term_id.get(_t)
                if _j is None:
                    continue
                _df_t = _df[_t]
                _idf = math.log(1.0 + (_N - _df_t + 0.5) / (_df_t + 0.5))
                _tf = (self.k1 + 1) * _cnt / (_cnt + self.k1 * (1 - self.b + self.b * _dl / _avgdl))
                _rows.append(_r); _cols.append(_j); _vals.append(_idf * _tf)
        self.M_ = sparse.csr_matrix((_vals, (_rows, _cols)),
                                    shape=(len(docs), len(_terms))).astype(np.float32)
        return self


class GenreProfile:
    """W-weighted Jaccard of genre sets, vectorised via genre incidence.
    score(u, j) = sum_h W[u,h] * |G_h & G_j| / |G_h | G_j| over history h."""

    def __init__(self):
        pass

    def fit(self, items, item_ids):
        _items_by_id = items.set_index("item_id")
        _genre_sets = []
        for _iid in item_ids:
            _g = _clean(_items_by_id.loc[_iid].get("genres")) if _iid in _items_by_id.index else ""
            _genre_sets.append({x.strip().lower() for x in _g.split(",") if x.strip()})
        _vocab = {g: i for i, g in enumerate(sorted({g for s in _genre_sets for g in s}))}
        _rows, _cols = [], []
        for _r, _s in enumerate(_genre_sets):
            for _g in _s:
                _rows.append(_r); _cols.append(_vocab[_g])
        self.G_ = sparse.csr_matrix((np.ones(len(_rows), dtype=np.float32), (_rows, _cols)),
                                     shape=(len(item_ids), len(_vocab)))
        self.genres_ = _genre_sets  # kept for pool-mode code
        return self

    def recommend(self, eval_users, viewed_csr, item_ids, W_eval, k=K):
        def score_fn(s, e):
            _inter = np.asarray(((W_eval[s:e] @ self.G_) @ self.G_.T).toarray(), dtype=np.float32)
            _hist_tot = np.asarray(W_eval[s:e] @ self.G_.sum(axis=1)).ravel()
            _union = _hist_tot[:, None] + np.asarray(self.G_.sum(axis=1)).ravel()[None, :] - _inter
            return np.divide(_inter, np.maximum(_union, 1e-9)).astype(np.float32)
        return recommend_from_scores(score_fn, eval_users, viewed_csr, item_ids, k=k)


class RandomModel:
    """Deterministic per-user random scores (seeded by user id)."""

    def fit(self, *args, **kwargs):
        return self

    def recommend(self, eval_users, viewed_csr, item_ids, k=K):
        def score_fn(s, e):
            _rng = np.random.default_rng(12345 + s)
            return _rng.random((e - s, len(item_ids))).astype(np.float32)
        return recommend_from_scores(score_fn, eval_users, viewed_csr, item_ids, k=k)
