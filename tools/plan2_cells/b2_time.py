import gc as _gc
_gc.collect(); torch.cuda.empty_cache()
# B2.1-B2.3 Time-aware CF: weighted training matrix (tau_cf), recency-weighted
# history at scoring time (tau_user), and Popular-decay blend (beta).
b2_results = {}
# B2.1: time-weighted training matrix for ItemKNN / EASE / iALS.
for _tau in [7.0, 30.0]:
    _Rw = data.time_weighted_matrix(train_df, user_ids_all, item_ids_all, tau_cf=_tau)
    _name = f"b2_knn_tau{int(_tau)}"
    _m = models.ItemKNN(neighbors=500, asym=0.5, shrinkage=0.0, device=DEVICE).fit(_Rw, pop_train)
    b2_results[_name] = log_eval(_name, {"model": "itemknn", "tau_cf": _tau},
                                 _m.recommend(val_users, val_viewed, item_ids_all, val_viewed, k=K), val_df)
    del _m
    _name = f"b2_ease_tau{int(_tau)}_lam1000"
    _m = models.EASER(lam=1000.0, device=DEVICE).fit(_Rw)
    b2_results[_name] = log_eval(_name, {"model": "ease", "tau_cf": _tau, "lam": 1000.0},
                                 _m.recommend(val_users, val_viewed, item_ids_all, val_viewed, k=K), val_df)
    del _m
    gc.collect(); torch.cuda.empty_cache()
# B2.2: recency-weighted TRAIN history at scoring time (never val views).
for _tau_u in [7.0, 30.0]:
    _hist = train_df[train_df["user_id"].isin(set(val_users))]
    _W_rec = data.time_weighted_matrix(_hist, user_ids_all, item_ids_all, tau_cf=_tau_u, t_ref=splits["val_start"])
    _W_rec = _W_rec[np.searchsorted(user_ids_all, val_users)]
    _name = f"b2_knn_recency_tau{int(_tau_u)}"
    _m = models.ItemKNN(neighbors=500, asym=0.5, shrinkage=0.0, device=DEVICE).fit(R_train, pop_train)
    b2_results[_name] = log_eval(_name, {"model": "itemknn", "tau_user": _tau_u},
                                 _m.recommend(val_users, val_viewed, item_ids_all, _W_rec, k=K), val_df)
    del _m; gc.collect(); torch.cuda.empty_cache()
# B2.3: Popular-decay blend over ItemKNN top-200.
_pop_decay = models.Popular(mode="decay", tau=1.0).fit(train_df, item_ids_all)
_knn_base = models.ItemKNN(neighbors=500, asym=0.5, shrinkage=0.0, device=DEVICE).fit(R_train, pop_train)
for _beta in [0.25, 0.5, 1.0, 2.0]:
    _name = f"b2_blend_knn_pop_beta{_beta}"
    _blend = models.PopularBlend(_knn_base, _pop_decay.scores, beta=_beta, top_n=200)
    b2_results[_name] = log_eval(_name, {"model": "blend", "beta": _beta},
                                 _blend.recommend(val_users, val_viewed, item_ids_all, val_viewed, k=K), val_df)
b2_results = pd.DataFrame(b2_results).T
b2_results
