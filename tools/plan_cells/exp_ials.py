ials_grid = [
    ("ials_base_f64_a10_r01_i12", {"factors": 64, "alpha": 10.0, "reg": 0.1, "iterations": 12}),
    ("ials_f128_a10_r01_i12", {"factors": 128, "alpha": 10.0, "reg": 0.1, "iterations": 12}),
    ("ials_f64_a5_r01_i12", {"factors": 64, "alpha": 5.0, "reg": 0.1, "iterations": 12}),
    ("ials_f64_a20_r01_i12", {"factors": 64, "alpha": 20.0, "reg": 0.1, "iterations": 12}),
    ("ials_f64_a10_r1_i12", {"factors": 64, "alpha": 10.0, "reg": 1.0, "iterations": 12}),
    ("ials_f64_a10_r01_i12_pct", {"factors": 64, "alpha": 10.0, "reg": 0.1, "iterations": 12,
                                   "confidence": "pct"}),
    ("ials_f64_a10_r01_i12_scaled", {"factors": 64, "alpha": 10.0, "reg": 0.1, "iterations": 12,
                                      "reg_scaled": True}),
]
ials_results = {}
for _name, _cfg in ials_grid:
    _model = models.IALSModel(device=DEVICE, seed=SEED, **_cfg).fit(R_train, item_ids_all, user_ids_all)
    _reco = _model.recommend(val_users, val_viewed, item_ids_all, k=K)
    ials_results[_name] = log_eval(_name, {"model": "ials", **_cfg}, _reco, val_df)
    del _model
    gc.collect()
    torch.cuda.empty_cache()
ials_results = pd.DataFrame(ials_results).T
ials_results
