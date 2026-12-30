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


def _clean(s):
    return " ".join(str(s).split()) if s is not None and str(s) != "nan" else ""


def build_units(items, texts, informativeness="none", max_reviews=5):
    """Return {item_id: [(field, text), ...]}.

    Reviews: POSITIVE only (the whole texts_sample is POSITIVE — verified),
    text_masked, freshest first. informativeness='strict': drop units with
    <100 chars or <20 unique alphabetic tokens. On this corpus reviews are
    long/rich (median 2046 chars, 171 unique tokens), so 'strict' is a
    near no-op; the corpus-defect fix is token-chunking in encode_units.
    """
    units = {}
    for _, row in items.iterrows():
        doc = ". ".join(x for x in [_clean(row.get("title")), _clean(row.get("genres")),
                                    _clean(row.get("description")),
                                    _clean(row.get("keywords"))] if x)
        units[int(row["item_id"])] = [("metadata", doc)] if doc else []

    rev = texts[texts["sentiment"] == "POSITIVE"].copy()
    rev["_date"] = rev["date"].astype(str)
    rev = rev.sort_values("_date", ascending=False)
    col = "text_masked" if "text_masked" in rev.columns else "text"
    for item_id, group in rev.groupby("kion_item_id"):
        for _, r in group.head(max_reviews).iterrows():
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

    model = SentenceTransformer(model_name, device=device, local_files_only=True,
                                trust_remote_code=False)
    model.max_seq_length = max_len
    # Split long units into max_len token chunks (no truncation, no dropped
    # reviews): a unit becomes several chunk texts, pooled with the rest.
    def _chunks(text):
        _ids = model.tokenizer(prefix + text, add_special_tokens=False)["input_ids"]
        _span = max(max_len - 2, 8)
        if len(_ids) <= _span:
            return [text]
        return [model.tokenizer.decode(_ids[_s:_s + _span], skip_special_tokens=True)
                for _s in range(0, len(_ids), _span)]
    _n_units = sum(len(v) for v in units.values())
    _n_chunks = sum(len(_chunks(t)) for _v in units.values() for _, t in _v)
    report = {"model": model_name, "max_len": max_len, "prefix": prefix,
              "pooling": pooling, "chunked": True,
              "chunk_rate": float(1 - _n_units / max(_n_chunks, 1)),
              "n_items": len(item_ids), "n_units": _n_units, "n_chunks": _n_chunks,
              "units_hash": units_hash(units), "from_cache": False}

    out = np.zeros((len(item_ids), model.get_sentence_embedding_dimension()),
                   dtype=np.float32)
    pos = {int(i): p for p, i in enumerate(item_ids)}
    for item_id in item_ids:
        us = units.get(int(item_id), [])
        if not us:
            continue
        _texts = [prefix + _c for _, _t in us for _c in _chunks(_t)]
        vecs = model.encode(_texts, batch_size=batch_size,
                            normalize_embeddings=True, show_progress_bar=False,
                            convert_to_numpy=True)
        out[pos[int(item_id)]] = vecs.mean(axis=0)
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
    np.save(npy, out)
    meta = {**report, "item_ids_hash": hashlib.sha256(
        np.asarray(item_ids).tobytes()).hexdigest()[:16]}
    sidecar.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return out, meta
