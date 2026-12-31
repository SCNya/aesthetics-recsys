import gc as _gc
_gc.collect(); torch.cuda.empty_cache()
# D2 fast H1 test: ridge mapper text -> PPMI-SVD (128), reviewed items only.
# Arms: D (metadata), D+R, D+R_shuf (reviews of another film, matched count/length),
# D+filler (descriptions of unrelated films, same token length), R (reviews only).
from src import itemlevel as _il2
_d2_units_all = textmod.build_units(items, texts, informativeness="none", max_reviews=8, seed=SEED)
_d2_meta = {i: [u for u in us if u[0] == "metadata"] for i, us in _d2_units_all.items()}
_d2_rev = {i: [u for u in us if u[0] == "review"] for i, us in _d2_units_all.items()}
_d2_reviewed = np.array([len(_d2_rev.get(int(i), [])) > 0 for i in item_ids_all])
# Shuffled reviews: permute review lists across items with >=1 review, matched by count.
_d2_rev_ids = np.array([int(i) for i in item_ids_all if len(_d2_rev.get(int(i), [])) > 0])
_d2_perm = np.random.default_rng(SEED).permutation(_d2_rev_ids)
_d2_shuf = {int(_src): _d2_rev[int(_src)] for _src in _d2_rev_ids}
_d2_shuf = {int(_dst): _d2_shuf[int(_src)] for _dst, _src in zip(_d2_rev_ids, _d2_perm)}
def _arm_units(arm):
    if arm == "D":
        return _d2_meta
    if arm == "R":
        return _d2_rev
    if arm == "D+R":
        return {i: _d2_meta.get(i, []) + _d2_rev.get(i, []) for i in _d2_meta}
    if arm == "D+R_shuf":
        return {i: _d2_meta.get(i, []) + _d2_shuf.get(int(i), []) for i in _d2_meta}
    if arm == "D+filler":
        _descs = [u[1] for us in _d2_meta.values() for u in us if u[1]]
        _rng = np.random.default_rng(SEED + 1)
        return {i: _d2_meta.get(i, []) + [("review", _descs[int(_rng.integers(len(_descs)))])]
                for i in _d2_meta}
    raise ValueError(arm)
_d2_embs = {}
for _arm in ["D", "D+R", "D+R_shuf", "D+filler", "R"]:
    _d2_embs[_arm], _rep = textmod.encode_units(_arm_units(_arm), item_ids_all, MODEL_NAME,
                                                DERIVED / "emb_units", device=DEVICE, max_len=128)
    print(f"arm {_arm}: cache={_rep.get('from_cache')} chunks={_rep.get('n_chunks')} wall={_rep.get('wall_s')}s")
_U = _il2.universe(R_train)
_d2_rows = []
for _seed in [0, 1, 2]:
    _folds = _il2.make_folds(_U, _d2_reviewed, pop_train, n_folds=5, seed=_seed)
    for _fi, _fold_idx in enumerate(_folds):
        _held = _U[_fold_idx]; _held = _held[_d2_reviewed[_held]]
        _cand = np.setdiff1d(_U, _U[_fold_idx], assume_unique=True)
        _cand = _cand[_d2_reviewed[_cand]]
        if len(_held) == 0 or len(_cand) == 0:
            continue
        _labs = _il2.labels_for_fold(R_train, _U, _fold_idx)
        _R_cf = R_train.tocsc().copy()
        for _c in _U[_fold_idx]:
            _R_cf.data[_R_cf.indptr[_c]:_R_cf.indptr[_c + 1]] = 0
        _R_cf = _R_cf.tocsr()
        _target = _il2.ppmi_svd(_R_cf, dim=128)
        _train_pos = np.setdiff1d(_U, _U[_fold_idx], assume_unique=True)
        _train_pos = _train_pos[_d2_reviewed[_train_pos]]
        from sklearn.linear_model import Ridge
        for _arm, _emb in _d2_embs.items():
            _ridge = Ridge(alpha=10.0).fit(_emb[_train_pos], _target[_train_pos])
            _pred = _ridge.predict(_emb[_held])
            _pred = _pred / np.maximum(np.linalg.norm(_pred, axis=1, keepdims=True), 1e-9)
            _tn = _target / np.maximum(np.linalg.norm(_target, axis=1, keepdims=True), 1e-9)
            _reco = {int(_h): _cand[np.argsort(-(_pred[_j] @ _tn[_cand].T))[:20]].tolist()
                     for _j, _h in enumerate(_held)}
            _pi = _il2.item_metrics(_reco, {int(_h): _labs[int(_h)] for _h in _held})
            _pi["arm"], _pi["fold"], _pi["fold_seed"] = _arm, _fi, _seed
            _d2_rows.append(_pi)
            del _ridge, _pred
        del _R_cf, _target, _tn, _labs
        gc.collect()
_d2_all = pd.concat(_d2_rows)
RunLog("val/d2_h1", {"model": "ridge_text_to_ppmi"}, seed=SEED).finish(
    {"model": "ridge_text_to_ppmi"}, per_user=_d2_all)
_d2_summary = (_d2_all.groupby(["arm", "label"])[["HitRate@10", "Recall@20", "NDCG@20", "MRR"]].mean()
               .reset_index().sort_values(["label", "Recall@20"], ascending=[True, False]))
print(_d2_summary.to_string(index=False))
_d2_summary
