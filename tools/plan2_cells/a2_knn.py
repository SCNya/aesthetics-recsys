# A2.3 ItemKNN: neighbours {500, 1000} x asym {0.4, 0.5, 0.6} x shrinkage {0, 10}
# (val is flat in neighbours above 200; this is a confirmation sweep only).
knn2_results = {}
for _n in [500, 1000]:
    for _a in [0.4, 0.5, 0.6]:
        for _s in [0.0, 10.0]:
            _name = f"knn2_n{_n}_a{_a}_s{int(_s)}"
            _model = models.ItemKNN(neighbors=_n, asym=_a, shrinkage=_s, device=DEVICE).fit(R_train, pop_train)
            _reco = _model.recommend(val_users, val_viewed, item_ids_all, val_viewed, k=K)
            knn2_results[_name] = log_eval(_name, {"model": "itemknn", "neighbors": _n, "asym": _a,
                                                    "shrinkage": _s}, _reco, val_df)
            del _model
            gc.collect()
            torch.cuda.empty_cache()
knn2_results = pd.DataFrame(knn2_results).T
knn2_results
