val_users, val_viewed, val_W = eval_users_viewed(val_df)
pop_results = {}
for _name, _cfg in [
    ("popular_all", {"mode": "all"}),
    ("popular_decay_tau1", {"mode": "decay", "tau": 1.0}),
    ("popular_decay_tau3", {"mode": "decay", "tau": 3.0}),
    ("popular_decay_tau7", {"mode": "decay", "tau": 7.0}),
    ("popular_decay_tau14", {"mode": "decay", "tau": 14.0}),
    ("popular_decay_tau30", {"mode": "decay", "tau": 30.0}),
    ("popular_last7d", {"mode": "last_days", "last_days": 7}),
]:
    _model = models.Popular(**_cfg).fit(train_df, item_ids_all)
    _reco = _model.recommend(val_users, val_viewed, item_ids_all, k=K)
    pop_results[_name] = log_eval(_name, {"model": "popular", **_cfg}, _reco, val_df)
pop_results = pd.DataFrame(pop_results).T
pop_results
