import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    return


@app.cell(hide_code=True)
def _():
    import gc
    import json
    import time
    from pathlib import Path

    import numpy as np
    import pandas as pd
    import torch

    from src import baselines, data, metrics, models, text as textmod
    from src.runlog import RunLog

    ROOT = Path.cwd()
    DERIVED = ROOT / "dataset" / "derived"
    DERIVED.mkdir(parents=True, exist_ok=True)
    SEED = 42
    K = 10
    CHUNK = 2000
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={DEVICE}  torch={torch.__version__}")


    MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    return (
        DERIVED,
        DEVICE,
        K,
        MODEL_NAME,
        RunLog,
        SEED,
        baselines,
        data,
        gc,
        json,
        metrics,
        models,
        np,
        pd,
        textmod,
        torch,
    )


@app.cell(hide_code=True)
def _(K, RunLog, SEED, data, metrics, np):
    interactions = data.load_interactions()
    items = data.load_items()
    texts = data.load_texts()
    splits = data.build_splits(interactions, val_days=7, test_days=7)
    train_df, val_df, test_df = splits["train"], splits["val"], splits["test"]
    print(f"train {splits['val_start']}  val [{splits['val_start']}, {splits['test_start']})  "
          f"test >= {splits['test_start']}")
    print(f"positive views: train={len(train_df)} val={len(val_df)} test={len(test_df)}")
    assert splits["val"]["last_watch_dt"].max() < splits["test_start"], "val/test overlap!"

    user_ids_all = np.sort(interactions["user_id"].unique())
    item_ids_all = np.sort(items["item_id"].unique())
    R_train, W_train = data.build_matrices(train_df, user_ids_all, item_ids_all)
    # Confidence sources for iALS (N1): pct matrix (.data = watched_pct) and
    # logdur matrix (.data = total_dur) — fitting pct on binary R_train is a no-op.
    PCT_train = data.build_value_matrix(train_df, user_ids_all, item_ids_all, "pct")
    LOGDUR_train = data.build_value_matrix(train_df, user_ids_all, item_ids_all, "logdur")
    print(f"review train boundary: {data.REVIEW_TRAIN_END}; texts split={texts['split'].value_counts().to_dict()}")
    pop_train = data.popularity_by_item(train_df, item_ids_all)
    canon_map = data.canonical_map(texts)
    cold_val_items = data.cold_items(val_df, train_df, canon_map)
    cold_test_items = data.cold_items(test_df, train_df, canon_map)
    print(f"users={len(user_ids_all)} items={len(item_ids_all)} "
          f"mapped_canonical={len(canon_map)} cold_val={len(cold_val_items)} "
          f"cold_test={len(cold_test_items)}")


    def eval_users_viewed(eval_df):
        """Warm users of eval split + their train-viewed csr (aligned rows)."""
        warm_users = np.sort(eval_df.loc[eval_df["user_id"].isin(
            set(train_df["user_id"])), "user_id"].unique())
        pos = np.searchsorted(user_ids_all, warm_users)
        return warm_users, R_train[pos], W_train[pos]


    def log_eval(tag, config, reco, gt_df, extra=None):
        """Metrics + hubness + decile shares -> runs/<tag>/ ; returns metric dict.

        Persists per_user.parquet (N6) so paired bootstrap CIs can be computed.
        """
        _m, _pu = metrics.evaluate_recos(
            reco, gt_df, K=K, catalog_size=len(item_ids_all),
            popularity={int(i): int(c) for i, c in zip(item_ids_all, pop_train)},
            return_per_user=True)
        _m["hubness_skew"] = metrics.hubness_skew(reco, K=K)
        _m.update(metrics.popularity_decile_shares(reco, pop_train, item_ids_all, K=K))
        _log = RunLog(f"val/{tag}", config, seed=SEED)
        _log.finish(_m, extra=extra, per_user=_pu)
        print(f"{tag:42s} Recall@10={_m['Recall@K']:.4f} MAP@10={_m['MAP@K']:.4f} "
              f"NDCG@10={_m['NDCG@K']:.4f} Cov={_m['Coverage@K']:.3f} Nov={_m['Novelty@K']:.3f}")
        return _m


    val_users, val_viewed, val_W = eval_users_viewed(val_df)
    return (
        LOGDUR_train,
        PCT_train,
        R_train,
        cold_test_items,
        cold_val_items,
        item_ids_all,
        items,
        log_eval,
        pop_train,
        splits,
        texts,
        train_df,
        user_ids_all,
        val_W,
        val_df,
        val_users,
        val_viewed,
    )


@app.cell(hide_code=True)
def _(
    K,
    item_ids_all,
    log_eval,
    models,
    pd,
    train_df,
    val_df,
    val_users,
    val_viewed,
):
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


@app.cell(hide_code=True)
def _(
    DEVICE,
    K,
    R_train,
    gc,
    item_ids_all,
    log_eval,
    models,
    pd,
    torch,
    val_df,
    val_users,
    val_viewed,
):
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


@app.cell(hide_code=True)
def _(
    DEVICE,
    K,
    R_train,
    gc,
    item_ids_all,
    log_eval,
    models,
    pd,
    pop_train,
    torch,
    val_df,
    val_users,
    val_viewed,
):
    # A2.3 ItemKNN: neighbours {500, 1000} x asym {0.4, 0.5, 0.6} x shrinkage {0, 10}
    # (val is flat in neighbours above 200; this is a confirmation sweep only).
    knn2_results = {}
    for _n in [500, 1000]:
        for _a in [0.4, 0.5, 0.6]:
            for _s in [0.0, 10.0]:
                _name = f"knn2_n{_n}_a{_a}_s{int(_s)}"
                _model = models.ItemKNN(neighbors=_n, asym=_a, shrinkage=_s, device=DEVICE).fit(R_train, pop_train)
                _reco = _model.recommend(val_users, val_viewed, item_ids_all, val_viewed, k=K)
                knn2_results[_name] = log_eval(_name, {"model": "itemknn", "neighbors": _n, "asym": _a,
                                                        "shrinkage": _s}, _reco, val_df)
                del _model
                gc.collect()
                torch.cuda.empty_cache()
    knn2_results = pd.DataFrame(knn2_results).T
    knn2_results


@app.cell(hide_code=True)
def _(
    DEVICE,
    K,
    LOGDUR_train,
    PCT_train,
    R_train,
    SEED,
    gc,
    item_ids_all,
    log_eval,
    models,
    np,
    pd,
    torch,
    user_ids_all,
    val_df,
    val_users,
    val_viewed,
):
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


@app.cell(hide_code=True)
def _(
    DERIVED,
    DEVICE,
    K,
    MODEL_NAME,
    RunLog,
    SEED,
    baselines,
    cold_test_items,
    cold_val_items,
    item_ids_all,
    items,
    metrics,
    models,
    np,
    pd,
    textmod,
    texts,
    val_W,
    val_df,
    val_users,
    val_viewed,
):
    # A2.6 Cold-protocol upgrade (N4): review coverage of natural-cold items +
    # pool-mode evaluation (candidates = cold items only; random Recall@10 ~ 10/154).
    _review_items = texts.drop_duplicates("kion_item_id")["kion_item_id"].astype(int)
    _review_counts = texts.groupby("kion_item_id").size()
    for _label, _cold in [("val", cold_val_items), ("test", cold_test_items)]:
        _has1 = sum(1 for _i in _cold if _i in _review_counts.index)
        _has2 = sum(1 for _i in _cold if _review_counts.get(_i, 0) >= 2)
        print(f"cold {_label}: {len(_cold)} items; >=1 review: {_has1}; >=2 reviews: {_has2}")
    # Pool-mode: rank only within cold items. Text mean profile vs cold embeddings.
    units_pool = textmod.build_units(items, texts, informativeness="none", max_reviews=8, seed=SEED)
    emb_pool, _rep = textmod.encode_units(units_pool, item_ids_all, MODEL_NAME,
                                          DERIVED / "emb_units", device=DEVICE, max_len=128)
    print("pool encode:", _rep.get("from_cache"), "chunks:", _rep.get("n_chunks"),
          "wall_s:", _rep.get("wall_s"))
    _cold_pos = np.array([np.searchsorted(item_ids_all, _i) for _i in sorted(cold_val_items)])
    _cold_ids = item_ids_all[_cold_pos]
    _val_cold_gt = val_df[val_df["item_id"].isin(set(_cold_ids))].copy()
    print(f"cold-pool GT: {len(_val_cold_gt)} views, {_val_cold_gt['user_id'].nunique()} users")

    def _pool_eval(tag, score_fn):
        _reco = models.recommend_from_scores(score_fn, val_users, val_viewed, _cold_ids, k=K)
        _m = metrics.evaluate_recos(_reco, _val_cold_gt, K=K, catalog_size=len(_cold_ids),
                                    popularity={int(i): 0 for i in _cold_ids}, return_per_user=True)
        RunLog(f"val/cold_pool/{tag}", {"model": tag, "protocol": "cold_pool"},
               seed=SEED).finish(_m[0], per_user=_m[1])
        print(f"cold_pool {tag:24s} Recall@10={_m[0]['Recall@K']:.4f} MAP@10={_m[0]['MAP@K']:.4f} "
              f"NDCG@10={_m[0]['NDCG@K']:.4f}")
        return _m[0]

    def _text_pool_score(s, e):
        _W = val_W[s:e].toarray()
        _prof = _W @ emb_pool
        _prof = _prof / np.maximum(np.linalg.norm(_prof, axis=1, keepdims=True), 1e-9)
        return _prof @ emb_pool[_cold_pos].T

    _pool_results = {}
    _pool_results["text_mean"] = _pool_eval("text_mean", _text_pool_score)
    _pool_results["random"] = _pool_eval("random", lambda s, e: np.random.default_rng(99 + s).random((e - s, len(_cold_ids))).astype(np.float32))
    # Genre pool: Jaccard between user history genres and cold item genres.
    _genre_model = baselines.GenreProfile().fit(items, item_ids_all)
    def _genre_pool_score(s, e):
        _W = val_W[s:e].toarray()
        _out = np.zeros((e - s, len(_cold_ids)), dtype=np.float32)
        for _r in range(e - s):
            for _h in np.nonzero(_W[_r] > 0)[0]:
                _gh = _genre_model.genres_[_h]
                if not _gh:
                    continue
                for _c, _cp in enumerate(_cold_pos):
                    _gc = _genre_model.genres_[_cp]
                    if _gc:
                        _out[_r, _c] += _W[_r, _h] * len(_gh & _gc) / len(_gh | _gc)
        return _out
    _pool_results["genre"] = _pool_eval("genre", _genre_pool_score)
    _pool_results = pd.DataFrame(_pool_results).T
    _pool_results


@app.cell(hide_code=True)
def _(
    DEVICE,
    K,
    R_train,
    data,
    gc,
    item_ids_all,
    log_eval,
    models,
    np,
    pd,
    pop_train,
    splits,
    torch,
    train_df,
    user_ids_all,
    val_df,
    val_users,
    val_viewed,
):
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


@app.cell(hide_code=True)
def _(SEED, cold_test_items, cold_val_items, np, train_df):
    # E2.1 Pair construction (train only). Forbidden = natural-cold val/test items
    # (held-out fold items are filtered per fold at training time, not here).
    # DO NOT TRAIN YET: this cell only builds and reports the pair set.
    from src import pairs as pairmod
    _a, _b, _w = pairmod.coview_pairs(train_df, max_pairs_per_user=20, window=5, seed=SEED)
    print(f"co-view pairs (raw): {len(_a)}")
    _a, _b = pairmod.filter_pairs(_a, _b, forbidden_items=set(cold_val_items) | set(cold_test_items))
    print(f"co-view pairs (after cold exclusion): {len(_a)}")
    _author = pairmod.author_pairs()
    print(f"author pairs (raw): {len(_author)}")
    _author = _author[~np.isin(_author[:, 0], list(set(cold_val_items) | set(cold_test_items))) &
                      ~np.isin(_author[:, 1], list(set(cold_val_items) | set(cold_test_items)))]
    print(f"author pairs (after cold exclusion): {len(_author)}")
    pair_stats = {"n_coview": int(len(_a)), "n_author": int(len(_author)),
                  "coview_items_covered": int(len(set(_a.tolist()) | set(_b.tolist())))}
    print(pair_stats)


@app.cell(hide_code=True)
def _():
    # F2 rolling-origin reranker (PREPARED, NOT RUN: needs `uv add catboost`
    # and the E2 encoder). Features per candidate: per-source rank/score, item age,
    # popularity 1/7/30d, user history stats, encoder cosines, genre overlap, is_cold.
    # Origins: T-14d (train), T-7d (selection), T (test, G-TEST only).
    raise RuntimeError("F2 prepared only: install catboost and run after E2 gate.")


@app.cell(hide_code=True)
def _(json, pd):
    # Summary of all val runs in runs/val/* (excluding cold_pool/per-user artefacts).
    import glob
    _rows = []
    for _f in sorted(glob.glob("runs/val/*/metrics.json")):
        try:
            _m = json.load(open(_f, encoding="utf-8"))
        except Exception:
            continue
        if "Recall@K" in _m:
            _rows.append({"run": _f.removeprefix("runs/val/").removesuffix("/metrics.json"),
                          "model": _m.get("model", "?"), "Recall@K": _m["Recall@K"],
                          "MAP@K": _m.get("MAP@K"), "NDCG@K": _m.get("NDCG@K"),
                          "Coverage@K": _m.get("Coverage@K"), "Novelty@K": _m.get("Novelty@K"),
                          "hubness_skew": _m.get("hubness_skew")})
    summary2_table = pd.DataFrame(_rows).sort_values("Recall@K", ascending=False)
    summary2_table


@app.cell(hide_code=True)
def _(
    DERIVED,
    DEVICE,
    MODEL_NAME,
    SEED,
    cold_test_items,
    cold_val_items,
    item_ids_all,
    items,
    np,
    textmod,
    texts,
    train_df,
):
    # E2.2 Rung 1 projector training on cached MiniLM embeddings.
    # >>> PREPARED, NOT RUN: the human launches this cell themselves. <<<
    # Estimate first: 100-step smoke, extrapolate, then full run with checkpoints.
    from src import encoder as encmod
    from src import pairs as _pairmod2
    # Encode units once (cached by hash) for the D+R arm.
    _units_tr = textmod.build_units(items, texts, informativeness="none", max_reviews=8, seed=SEED)
    _emb_tr, _rep_tr = textmod.encode_units(_units_tr, item_ids_all, MODEL_NAME,
                                            DERIVED / "emb_units", device=DEVICE, max_len=128)
    print("encode:", _rep_tr)
    # Co-view pairs as positions into item_ids_all, cold items excluded.
    _a_ids, _b_ids, _w = _pairmod2.coview_pairs(train_df, max_pairs_per_user=20, window=5, seed=SEED)
    _a_ids, _b_ids = _pairmod2.filter_pairs(_a_ids, _b_ids, forbidden_items=set(cold_val_items) | set(cold_test_items))
    _pos = {int(v): i for i, v in enumerate(item_ids_all)}
    _a_pos = np.array([_pos[int(x)] for x in _a_ids if int(x) in _pos], dtype=np.int64)
    _b_pos = np.array([_pos[int(x)] for x in _b_ids if int(x) in _pos], dtype=np.int64)
    # Smoke: 100 steps first.
    _model_smoke, _hist_smoke = encmod.train_projector(
        _emb_tr, _a_pos[:512], _b_pos[:512], epochs=1, batch=256, seed=SEED, device=DEVICE)
    print(f"smoke 100-step loss: first={_hist_smoke[0]:.4f} last={_hist_smoke[-1]:.4f}")
    # Full run (uncomment / run by the human after the smoke estimate):
    # _model, _hist = encmod.train_projector(_emb_tr, _a_pos, _b_pos, epochs=20,
    #                                         batch=256, seed=SEED, device=DEVICE)
    # torch.save({"state": _model.state_dict(), "history": _hist},
    #            DERIVED / "projector_rung1_seed42.pt")
    print("READY: uncomment the full-run block to train (human action).")


@app.cell(hide_code=True)
def _(
    DERIVED,
    DEVICE,
    MODEL_NAME,
    R_train,
    RunLog,
    SEED,
    gc,
    item_ids_all,
    items,
    np,
    pd,
    pop_train,
    textmod,
    texts,
    torch,
):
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


if __name__ == "__main__":
    app.run()
