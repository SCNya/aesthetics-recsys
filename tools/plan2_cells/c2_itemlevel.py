import gc as _gc
_gc.collect(); torch.cuda.empty_cache()
# C2 item-level harness (4.1/4.3): universe, stratified folds, LIFT/COS labels,
# PPMI-SVD target with fold columns zeroed, reference rows.
from src import itemlevel as _il
_U = _il.universe(R_train)
print(f"universe |U| = {len(_U)} (min_support={_il.MIN_SUPPORT}); "
      f"reviewed share: {np.mean([int(i) in set(texts['kion_item_id'].astype(int)) for i in item_ids_all[_U]]):.3f}")
_has_rev = np.array([int(i) in set(texts["kion_item_id"].astype(int)) for i in item_ids_all], dtype=bool)
_c2_results = {}
for _seed in [0]:
    _folds = _il.make_folds(_U, _has_rev, pop_train, n_folds=5, seed=_seed)
    for _fi, _fold_idx in enumerate(_folds):
        _held = _U[_fold_idx]
        _cand = np.setdiff1d(_U, _held, assume_unique=True)
        _labs = _il.labels_for_fold(R_train, _U, _fold_idx)
        # PPMI-SVD target with held-out columns zeroed (cross-fitting).
        _R_cf = R_train.tocsc().copy()
        for _c in _held:
            _R_cf.data[_R_cf.indptr[_c]:_R_cf.indptr[_c + 1]] = 0
        _R_cf = _R_cf.tocsr()
        _emb = _il.ppmi_svd(_R_cf, dim=128)
        # Score: cosine of held-out item embedding vs candidate embeddings.
        _norm = _emb / np.maximum(np.linalg.norm(_emb, axis=1, keepdims=True), 1e-9)
        _reco = {}
        for _h in _held:
            _sims = _norm[_h] @ _norm[_cand].T
            _reco[int(_h)] = _cand[np.argsort(-_sims)[:20]].tolist()
        _pi = _il.item_metrics(_reco, _labs)
        _pi["fold"], _pi["fold_seed"] = _fi, _seed
        _tag = f"c2_ppmi_fold{_fi}_seed{_seed}"
        RunLog(f"val/{_tag}", {"model": "ppmi_svd", "fold": _fi, "fold_seed": _seed},
               seed=SEED).finish({"model": "ppmi_svd", "fold": _fi}, per_user=_pi)
        print(_tag, _il.summarise_item_metrics(_pi).to_dict("records"))
        del _R_cf, _emb, _norm, _labs, _reco
        gc.collect()
