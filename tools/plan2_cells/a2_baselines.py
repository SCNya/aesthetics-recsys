# A2.4 Missing baselines on val: TF-IDF / BM25 (metadata, metadata+reviews),
# genre-profile, random. Same log_eval (with per-user output) as every model.
base2_results = {}
for _name, _model, _fit in [
    ("tfidf_meta", baselines.TFIDFContent(source="metadata"), lambda m: m.fit(items, item_ids_all)),
    ("tfidf_meta_reviews", baselines.TFIDFContent(source="meta_reviews"),
     lambda m: m.fit(items, item_ids_all, texts=texts)),
    ("bm25_meta", baselines.BM25Content(source="metadata"), lambda m: m.fit(items, item_ids_all)),
    ("bm25_meta_reviews", baselines.BM25Content(source="meta_reviews"),
     lambda m: m.fit(items, item_ids_all, texts=texts)),
    ("genre_profile", baselines.GenreProfile(), lambda m: m.fit(items, item_ids_all)),
    ("random", baselines.RandomModel(), lambda m: m.fit()),
]:
    _fit(_model)
    _reco = _model.recommend(val_users, val_viewed, item_ids_all, val_W, k=K) \
        if _name != "random" else _model.recommend(val_users, val_viewed, item_ids_all, k=K)
    base2_results[_name] = log_eval(_name, {"model": _name}, _reco, val_df)
    del _model
    gc.collect()
base2_results = pd.DataFrame(base2_results).T
base2_results

del _model, _fit
import gc as _gc; _gc.collect(); torch.cuda.empty_cache()
