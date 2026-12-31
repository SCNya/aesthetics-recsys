"""Text units and hashed embedding cache (D2, D9, D10).

Documents are encoded as separate units (metadata; one unit per review),
pooled afterwards — MiniLM-L12 truncates at 128 tokens, so a concatenated
document would silently lose the reviews. The cache key hashes the model,
field, max_len, prefix, pooling and the text units themselves, with a
JSON sidecar.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _clean(s):
    return " ".join(str(s).split()) if s is not None and str(s) != "nan" else ""


def build_units(items, texts, informativeness="none", max_reviews=8, seed=42,
                review_train_end=None):
    """Return {item_id: [(field, text), ...]}.

    Reviews: POSITIVE only, and only the review-train side: rows with
    `split != 'train'` (when the column exists) or `date >= review_train_end`
    are dropped (N3 — texts_sample currently contains only train rows, so
    this is a guard, logged). Up to `max_reviews` reviews per item, chosen
    by a seeded deterministic sample (not 'freshest first').
    informativeness='strict': drop units with <100 chars or <20 unique
    alphabetic tokens — a near no-op on this corpus (median review 2046
    chars, 171 unique tokens); kept for parity, not recommended.
    """
    from src.data import REVIEW_TRAIN_END
    review_train_end = review_train_end or REVIEW_TRAIN_END
    units = {}
    for _, row in items.iterrows():
        doc = ". ".join(x for x in [_clean(row.get("title")), _clean(row.get("genres")),
                                    _clean(row.get("description")),
                                    _clean(row.get("keywords"))] if x)
        units[int(row["item_id"])] = [("metadata", doc)] if doc else []

    rev = texts[texts["sentiment"] == "POSITIVE"].copy()
    _n_before = len(rev)
    if "split" in rev.columns:
        rev = rev[rev["split"] == "train"]
    if "date" in rev.columns:
        rev = rev[pd.to_datetime(rev["date"], errors="coerce") < review_train_end]
    print(f"build_units: dropped {_n_before - len(rev)} review rows after train boundary")
    col = "text_masked" if "text_masked" in rev.columns else "text"
    _rng = np.random.default_rng(seed)
    for item_id, group in rev.groupby("kion_item_id"):
        _picked = group.sample(n=min(max_reviews, len(group)), random_state=int(_rng.integers(1 << 31)))
        for _, r in _picked.iterrows():
            t = _clean(r.get(col))
            if not t:
                continue
            if informativeness == "strict":
                toks = {w.lower() for w in t.split() if w.isalpha()}
                if len(t) < 100 or len(toks) < 20:
                    continue
            units.setdefault(int(item_id), []).append(("review", t))
    return units


def units_hash(units):
    h = hashlib.sha256()
    for item_id in sorted(units):
        for field, text in units[item_id]:
            h.update(f"{item_id}\t{field}\t{text}\n".encode("utf-8"))
    return h.hexdigest()[:16]


def cache_key(model_name, field, max_len, prefix, pooling, units):
    payload = json.dumps({"model": model_name, "field": field, "max_len": max_len,
                          "prefix": prefix, "pooling": pooling,
                          "units_hash": units_hash(units)}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def encode_units(units, item_ids, model_name, cache_dir, device="cuda",
                 max_len=128, prefix="", pooling="mean", batch_size=64):
    """Encode units, mean-pool per item. Returns (embeddings, report dict).

    Units longer than max_len are split into token chunks and pooled
    (never truncated). Cache: <cache_dir>/<key>.npy + <key>.json sidecar.
    """
    import torch
    from sentence_transformers import SentenceTransformer

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = cache_key(model_name, "units", max_len, prefix, pooling, units)
    npy, sidecar = cache_dir / f"{key}.npy", cache_dir / f"{key}.json"
    if npy.exists() and sidecar.exists():
        emb = np.load(npy)
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
        assert meta["item_ids_hash"] == hashlib.sha256(
            np.asarray(item_ids).tobytes()).hexdigest()[:16]
        return emb, {**meta, "from_cache": True}

    import time as _time
    _t0 = _time.time()
    model = SentenceTransformer(model_name, device=device, local_files_only=True,
                                trust_remote_code=False)
    model.max_seq_length = max_len
    # Flatten every unit of every item into one chunk list, tokenising once.
    _span = max(max_len - 2, 8)
    _texts, _owner = [], []
    for _p, _item_id in enumerate(item_ids):
        for _f, _t in units.get(int(_item_id), []):
            _ids = model.tokenizer(prefix + _t, add_special_tokens=False)["input_ids"]
            if len(_ids) <= _span:
                _texts.append(prefix + _t); _owner.append(_p)
            else:
                for _s in range(0, len(_ids), _span):
                    _texts.append(prefix + model.tokenizer.decode(
                        _ids[_s:_s + _span], skip_special_tokens=True))
                    _owner.append(_p)
    _n_units = sum(len(v) for v in units.values())
    report = {"model": model_name, "max_len": max_len, "prefix": prefix,
              "pooling": pooling, "chunked": True,
              "chunk_rate": float(1 - _n_units / max(len(_texts), 1)),
              "n_items": len(item_ids), "n_units": _n_units, "n_chunks": len(_texts),
              "units_hash": units_hash(units), "from_cache": False}
    # Sort by length so batches are homogeneous; encode in large batches,
    # halving the batch on OOM (N7).
    _order = np.argsort([len(t) for t in _texts], kind="stable")
    _sorted_texts = [_texts[_i] for _i in _order]
    _sorted_owner = np.asarray(_owner, dtype=np.int64)[_order]
    _dim = model.get_sentence_embedding_dimension()
    _sums = np.zeros((len(item_ids), _dim), dtype=np.float32)
    _cnts = np.zeros(len(item_ids), dtype=np.float32)
    _bs = max(batch_size, 256)
    for _start in range(0, len(_sorted_texts), _bs):
        _chunk = _sorted_texts[_start:_start + _bs]
        while True:
            try:
                _vecs = model.encode(_chunk, batch_size=len(_chunk),
                                     normalize_embeddings=True, show_progress_bar=False,
                                     convert_to_numpy=True)
                break
            except RuntimeError as _e:  # OOM: halve and retry this chunk
                if "out of memory" not in str(_e).lower() or len(_chunk) <= 8:
                    raise
                torch.cuda.empty_cache()
                _bs = max(len(_chunk) // 2, 8)
                _mid = len(_chunk) // 2
                _vecs = np.concatenate([
                    model.encode(_chunk[:_mid], batch_size=_mid, normalize_embeddings=True,
                                 show_progress_bar=False, convert_to_numpy=True),
                    model.encode(_chunk[_mid:], batch_size=len(_chunk) - _mid,
                                 normalize_embeddings=True, show_progress_bar=False,
                                 convert_to_numpy=True)], axis=0)
                break
        _own = _sorted_owner[_start:_start + len(_chunk)]
        np.add.at(_sums, _own, _vecs)
        np.add.at(_cnts, _own, 1.0)
    out = _sums / np.maximum(_cnts[:, None], 1.0)
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
    report["wall_s"] = round(_time.time() - _t0, 1)
    report["peak_gpu_gb"] = (round(torch.cuda.max_memory_allocated() / 1e9, 3)
                             if torch.cuda.is_available() else None)
    np.save(npy, out)
    meta = {**report, "item_ids_hash": hashlib.sha256(
        np.asarray(item_ids).tobytes()).hexdigest()[:16]}
    sidecar.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return out, meta
