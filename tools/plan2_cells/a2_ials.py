# A2.3 iALS random search (N1, N2): confidence fitted on the proper matrix
# (pct -> PCT_train, logdur -> LOGDUR_train, binary -> R_train). <= 30 trials.
_ials_rng = np.random.default_rng(SEED)
_ials_trials = []
for _i in range(20):
    _ials_trials.append({
        "factors": int(_ials_rng.choice([64, 128, 256])),
        "alpha": float(_ials_rng.choice([20.0, 40.0, 80.0, 160.0])),
        "reg": float(_ials_rng.choice([1.0, 10.0, 100.0, 1000.0])),
        "iterations": int(_ials_rng.choice([12, 20])),
        "confidence": str(_ials_rng.choice(["binary", "pct", "logdur"])),
        "reg_scaled": bool(_ials_rng.integers(0, 2)),
    })
_ials_trials += [
    {"factors": 64, "alpha": 20.0, "reg": 1.0, "iterations": 12, "confidence": "pct", "reg_scaled": False},
    {"factors": 64, "alpha": 40.0, "reg": 1.0, "iterations": 12, "confidence": "pct", "reg_scaled": False},
    {"factors": 64, "alpha": 20.0, "reg": 1.0, "iterations": 12, "confidence": "logdur", "reg_scaled": False},
    {"factors": 128, "alpha": 40.0, "reg": 10.0, "iterations": 20, "confidence": "binary", "reg_scaled": True},
]
_ials_src = {"binary": R_train, "pct": PCT_train, "logdur": LOGDUR_train}
ials2_results = {}
for _i, _cfg in enumerate(_ials_trials):
    _name = (f"ials2_t{_i}_f{_cfg['factors']}_a{int(_cfg['alpha'])}_r{int(_cfg['reg'])}"
             f"_i{_cfg['iterations']}_{_cfg['confidence']}" + ("_rs" if _cfg["reg_scaled"] else ""))
    _model = models.IALSModel(device=DEVICE, seed=SEED, **_cfg).fit(
        _ials_src[_cfg["confidence"]], item_ids_all, user_ids_all)
    _reco = _model.recommend(val_users, val_viewed, item_ids_all, k=K)
    ials2_results[_name] = log_eval(_name, {"model": "ials", **_cfg}, _reco, val_df)
    del _model
    gc.collect()
    torch.cuda.empty_cache()
ials2_results = pd.DataFrame(ials2_results).T
ials2_results
