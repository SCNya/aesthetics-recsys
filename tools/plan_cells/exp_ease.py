ease_results = {}
for _lam in [100.0, 500.0, 1000.0, 5000.0, 10000.0, 50000.0]:
    _name = f"ease_lam{int(_lam)}"
    _model = models.EASER(lam=_lam, device=DEVICE).fit(R_train)
    _reco = _model.recommend(val_users, val_viewed, item_ids_all, val_viewed, k=K)
    ease_results[_name] = log_eval(_name, {"model": "ease", "lam": _lam}, _reco, val_df)
    del _model
    gc.collect()
    torch.cuda.empty_cache()
ease_results = pd.DataFrame(ease_results).T
ease_results
