knn_grid = [
    ("knn_n100_a05_s0", {"neighbors": 100, "asym": 0.5, "shrinkage": 0.0}),
    ("knn_n200_a05_s0", {"neighbors": 200, "asym": 0.5, "shrinkage": 0.0}),
    ("knn_n500_a05_s0", {"neighbors": 500, "asym": 0.5, "shrinkage": 0.0}),
    ("knn_n100_a02_s0", {"neighbors": 100, "asym": 0.2, "shrinkage": 0.0}),
    ("knn_n100_a08_s0", {"neighbors": 100, "asym": 0.8, "shrinkage": 0.0}),
    ("knn_n100_a05_s10", {"neighbors": 100, "asym": 0.5, "shrinkage": 10.0}),
    ("knn_n100_a05_s50", {"neighbors": 100, "asym": 0.5, "shrinkage": 50.0}),
]
knn_results = {}
for _name, _cfg in knn_grid:
    _model = models.ItemKNN(device=DEVICE, **_cfg).fit(R_train, pop_train)
    _reco = _model.recommend(val_users, val_viewed, item_ids_all, val_viewed, k=K)
    knn_results[_name] = log_eval(_name, {"model": "itemknn", **_cfg}, _reco, val_df)
    del _model
    gc.collect()
knn_results = pd.DataFrame(knn_results).T
knn_results
