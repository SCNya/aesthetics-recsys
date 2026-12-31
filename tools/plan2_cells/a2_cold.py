import gc as _gc
_gc.collect(); torch.cuda.empty_cache()
# A2.6 Cold-protocol upgrade (N4): review coverage of natural-cold items +
# pool-mode evaluation (candidates = cold items only; random Recall@10 ~ 10/154).
_review_items = texts.drop_duplicates("kion_item_id")["kion_item_id"].astype(int)
_review_counts = texts.groupby("kion_item_id").size()
for _label, _cold in [("val", cold_val_items), ("test", cold_test_items)]:
    _has1 = sum(1 for _i in _cold if _i in _review_counts.index)
    _has2 = sum(1 for _i in _cold if _review_counts.get(_i, 0) >= 2)
    print(f"cold {_label}: {len(_cold)} items; >=1 review: {_has1}; >=2 reviews: {_has2}")
# Pool-mode: rank only within cold items. Text mean profile vs cold embeddings.
units_pool = textmod.build_units(items, texts, informativeness="none", max_reviews=8, seed=SEED)
emb_pool, _rep = textmod.encode_units(units_pool, item_ids_all, MODEL_NAME,
                                      DERIVED / "emb_units", device=DEVICE, max_len=128)
print("pool encode:", _rep.get("from_cache"), "chunks:", _rep.get("n_chunks"),
      "wall_s:", _rep.get("wall_s"))
_cold_pos = np.array([np.searchsorted(item_ids_all, _i) for _i in sorted(cold_val_items)])
_cold_ids = item_ids_all[_cold_pos]
_val_cold_gt = val_df[val_df["item_id"].isin(set(_cold_ids))].copy()
print(f"cold-pool GT: {len(_val_cold_gt)} views, {_val_cold_gt['user_id'].nunique()} users")

_val_viewed_cold = val_viewed[:, _cold_pos].tocsr()

def _pool_eval(tag, score_fn):
    _reco = models.recommend_from_scores(score_fn, val_users, _val_viewed_cold, _cold_ids, k=K)
    _m = metrics.evaluate_recos(_reco, _val_cold_gt, K=K, catalog_size=len(_cold_ids),
                                popularity={int(i): 0 for i in _cold_ids}, return_per_user=True)
    RunLog(f"val/cold_pool/{tag}", {"model": tag, "protocol": "cold_pool"},
           seed=SEED).finish(_m[0], per_user=_m[1])
    print(f"cold_pool {tag:24s} Recall@10={_m[0]['Recall@K']:.4f} MAP@10={_m[0]['MAP@K']:.4f} "
          f"NDCG@10={_m[0]['NDCG@K']:.4f}")
    return _m[0]

def _text_pool_score(s, e):
    _W = val_W[s:e].toarray()
    _prof = _W @ emb_pool
    _prof = _prof / np.maximum(np.linalg.norm(_prof, axis=1, keepdims=True), 1e-9)
    return _prof @ emb_pool[_cold_pos].T

_pool_results = {}
_pool_results["text_mean"] = _pool_eval("text_mean", _text_pool_score)
_pool_results["random"] = _pool_eval("random", lambda s, e: np.random.default_rng(99 + s).random((e - s, len(_cold_ids))).astype(np.float32))
# Genre pool: Jaccard between user history genres and cold item genres.
_genre_model = baselines.GenreProfile().fit(items, item_ids_all)
def _genre_pool_score(s, e):
    _W = val_W[s:e].toarray()
    _out = np.zeros((e - s, len(_cold_ids)), dtype=np.float32)
    for _r in range(e - s):
        for _h in np.nonzero(_W[_r] > 0)[0]:
            _gh = _genre_model.genres_[_h]
            if not _gh:
                continue
            for _c, _cp in enumerate(_cold_pos):
                _gc = _genre_model.genres_[_cp]
                if _gc:
                    _out[_r, _c] += _W[_r, _h] * len(_gh & _gc) / len(_gh | _gc)
    return _out
_pool_results["genre"] = _pool_eval("genre", _genre_pool_score)
_pool_results = pd.DataFrame(_pool_results).T
_pool_results
