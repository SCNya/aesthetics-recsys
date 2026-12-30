# Cold protocol (D8): mixed (all ground truth) vs cold-only (only cold items
# count as relevant). CF models must score 0 on cold items by construction.
val_cold_gt = val_df[val_df["item_id"].isin(cold_val_items)]
print(f"cold-only GT: {len(val_cold_gt)} views, {val_cold_gt['user_id'].nunique()} users")

cold_results = {}
_cold_models = [
    ("popular_all", models.Popular(mode="all").fit(train_df, item_ids_all),
     lambda m: m.recommend(val_users, val_viewed, item_ids_all, k=K)),
    ("ials_base", models.IALSModel(factors=64, alpha=10.0, reg=0.1, iterations=12,
                                   device=DEVICE, seed=SEED).fit(R_train, item_ids_all, user_ids_all),
     lambda m: m.recommend(val_users, val_viewed, item_ids_all, k=K)),
    ("knn_base", models.ItemKNN(neighbors=100, asym=0.5, shrinkage=0.0, device=DEVICE)
     .fit(R_train, pop_train),
     lambda m: m.recommend(val_users, val_viewed, item_ids_all, val_viewed, k=K)),
    ("ease_lam1000", models.EASER(lam=1000.0, device=DEVICE).fit(R_train),
     lambda m: m.recommend(val_users, val_viewed, item_ids_all, val_viewed, k=K)),
    # Content model is the only one that can score cold items (they have
    # embeddings from reviews/metadata even with zero train views).
    ("text_mean", models.TransformerContent(mode="mean", center=False)
     .fit(emb_none, R_train, pop_train),
     lambda m: m.recommend(val_users, val_viewed, item_ids_all, val_W, k=K)),
]
for _name, _model, _rec in _cold_models:
    _reco = _rec(_model)
    _cold_reco = _reco[_reco["item_id"].isin(cold_val_items)]
    print(f"{_name}: cold items in top-10: {_cold_reco.shape[0]} (expect 0 for CF)")
    _m = metrics.evaluate_recos(_reco, val_cold_gt, K=K, catalog_size=len(item_ids_all),
                                popularity={int(i): int(c) for i, c in zip(item_ids_all, pop_train)})
    _log = RunLog(f"val/cold_only/{_name}", {"model": _name, "protocol": "cold_only"}, seed=SEED)
    _log.finish(_m)
    cold_results[_name] = _m
    del _model
    gc.collect()
    torch.cuda.empty_cache()
cold_results = pd.DataFrame(cold_results).T
cold_results
