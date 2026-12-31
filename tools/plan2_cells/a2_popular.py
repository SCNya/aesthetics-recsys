# A2.3 Popular: last_days {1, 2, 3} (day resolution of last_watch_dt) + tau {1, 3, 7}.
pop2_results = {}
for _d in [1, 2, 3]:
    _name = f"pop2_last{_d}d"
    _reco = models.Popular(mode="last_days", last_days=_d).fit(train_df, item_ids_all).recommend(
        val_users, val_viewed, item_ids_all, k=K)
    pop2_results[_name] = log_eval(_name, {"model": "popular", "mode": "last_days", "last_days": _d},
                                   _reco, val_df)
for _tau in [1.0, 3.0, 7.0]:
    _name = f"pop2_decay_tau{int(_tau)}"
    _reco = models.Popular(mode="decay", tau=_tau).fit(train_df, item_ids_all).recommend(
        val_users, val_viewed, item_ids_all, k=K)
    pop2_results[_name] = log_eval(_name, {"model": "popular", "mode": "decay", "tau": _tau},
                                   _reco, val_df)
pop2_results = pd.DataFrame(pop2_results).T
pop2_results
