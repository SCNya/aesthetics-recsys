# A2.3 EASE^R: extend lambda beyond the previous grid edge (N2).
ease2_results = {}
for _lam in [1e5, 2e5, 5e5, 1e6]:
    _name = f"ease2_lam{int(_lam)}"
    _model = models.EASER(lam=_lam, device=DEVICE).fit(R_train)
    _reco = _model.recommend(val_users, val_viewed, item_ids_all, val_viewed, k=K)
    ease2_results[_name] = log_eval(_name, {"model": "ease", "lam": _lam}, _reco, val_df)
    del _model
    gc.collect()
    torch.cuda.empty_cache()
ease2_results = pd.DataFrame(ease2_results).T
ease2_results
