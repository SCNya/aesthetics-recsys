# A2.3 iALS t6+: only the 4 targeted trials (t0-t5 already on disk).
# Question: does pct / logdur beat binary at matched factors/reg?
import gc as _gc
_gc.collect(); torch.cuda.empty_cache()
_ials_src = {"binary": R_train, "pct": PCT_train, "logdur": LOGDUR_train}
_ials_tgt = [
    {"factors": 64, "alpha": 20.0, "reg": 1.0, "iterations": 12, "confidence": "pct", "reg_scaled": False},
    {"factors": 64, "alpha": 40.0, "reg": 1.0, "iterations": 12, "confidence": "pct", "reg_scaled": False},
    {"factors": 64, "alpha": 20.0, "reg": 1.0, "iterations": 12, "confidence": "logdur", "reg_scaled": False},
    {"factors": 128, "alpha": 40.0, "reg": 10.0, "iterations": 20, "confidence": "binary", "reg_scaled": True},
    {"factors": 256, "alpha": 40.0, "reg": 100.0, "iterations": 20, "confidence": "binary", "reg_scaled": True},
]
ials2_tgt_results = {}
for _i, _cfg in enumerate(_ials_tgt):
    _name = (f"ials2_tgt{_i}_f{_cfg['factors']}_a{int(_cfg['alpha'])}_r{int(_cfg['reg'])}"
             f"_i{_cfg['iterations']}_{_cfg['confidence']}" + ("_rs" if _cfg["reg_scaled"] else ""))
    _model = models.IALSModel(device=DEVICE, seed=SEED, **_cfg).fit(
        _ials_src[_cfg["confidence"]], item_ids_all, user_ids_all)
    _reco = _model.recommend(val_users, val_viewed, item_ids_all, k=K)
    ials2_tgt_results[_name] = log_eval(_name, {"model": "ials", **_cfg}, _reco, val_df)
    del _model
    gc.collect(); torch.cuda.empty_cache()
ials2_tgt_results = pd.DataFrame(ials2_tgt_results).T
ials2_tgt_results
