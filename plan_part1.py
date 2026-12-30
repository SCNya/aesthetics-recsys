import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _(mo):
    mo.md(r"""
    # plan_part1 — metric recovery (D1–D12)

    Эксперименты по `plan_part1.md`: val-окно, cold-протоколы, фиксы
    iALS / ItemKNN / Popular, unit-кодирование текста. Все эксперименты
    только на **val**; тест трогаем один раз в конце фазы (STOP-GATE).
    Framework — в `src/`, здесь только эксперименты и отчёты.
    """)


@app.cell(hide_code=True)
def _(
    DEVICE,
    K,
    R_train,
    SEED,
    gc,
    item_ids_all,
    log_eval,
    models,
    pd,
    torch,
    user_ids_all,
    val_df,
    val_users,
    val_viewed,
):
    ials_grid = [
        ("ials_base_f64_a10_r01_i12", {"factors": 64, "alpha": 10.0, "reg": 0.1, "iterations": 12}),
        ("ials_f128_a10_r01_i12", {"factors": 128, "alpha": 10.0, "reg": 0.1, "iterations": 12}),
        ("ials_f64_a5_r01_i12", {"factors": 64, "alpha": 5.0, "reg": 0.1, "iterations": 12}),
        ("ials_f64_a20_r01_i12", {"factors": 64, "alpha": 20.0, "reg": 0.1, "iterations": 12}),
        ("ials_f64_a10_r1_i12", {"factors": 64, "alpha": 10.0, "reg": 1.0, "iterations": 12}),
        ("ials_f64_a10_r01_i12_pct", {"factors": 64, "alpha": 10.0, "reg": 0.1, "iterations": 12,
                                       "confidence": "pct"}),
        ("ials_f64_a10_r01_i12_scaled", {"factors": 64, "alpha": 10.0, "reg": 0.1, "iterations": 12,
                                          "reg_scaled": True}),
    ]
    ials_results = {}
    for _name, _cfg in ials_grid:
        _model = models.IALSModel(device=DEVICE, seed=SEED, **_cfg).fit(R_train, item_ids_all, user_ids_all)
        _reco = _model.recommend(val_users, val_viewed, item_ids_all, k=K)
        ials_results[_name] = log_eval(_name, {"model": "ials", **_cfg}, _reco, val_df)
        del _model
        gc.collect()
        torch.cuda.empty_cache()
    ials_results = pd.DataFrame(ials_results).T
    ials_results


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
    val_df,
    val_users,
    val_viewed,
):
    knn_grid = [
        ("knn_n100_a05_s0", {"neighbors": 100, "asym": 0.5, "shrinkage": 0.0}),
        ("knn_n200_a05_s0", {"neighbors": 200, "asym": 0.5, "shrinkage": 0.0}),
        ("knn_n500_a05_s0", {"neighbors": 500, "asym": 0.5, "shrinkage": 0.0}),
        ("knn_n100_a02_s0", {"neighbors": 100, "asym": 0.2, "shrinkage": 0.0}),
        ("knn_n100_a08_s0", {"neighbors": 100, "asym": 0.8, "shrinkage": 0.0}),
        ("knn_n100_a05_s10", {"neighbors": 100, "asym": 0.5, "shrinkage": 10.0}),
        ("knn_n100_a05_s50", {"neighbors": 100, "asym": 0.5, "shrinkage": 50.0}),
    ]
    knn_results = {}
    for _name, _cfg in knn_grid:
        _model = models.ItemKNN(device=DEVICE, **_cfg).fit(R_train, pop_train)
        _reco = _model.recommend(val_users, val_viewed, item_ids_all, val_viewed, k=K)
        knn_results[_name] = log_eval(_name, {"model": "itemknn", **_cfg}, _reco, val_df)
        del _model
        gc.collect()
    knn_results = pd.DataFrame(knn_results).T
    knn_results


@app.cell(hide_code=True)
def _():
    import gc
    import json
    import time
    from pathlib import Path

    import numpy as np
    import pandas as pd
    import torch

    from src import data, metrics, models, text as textmod
    from src.runlog import RunLog

    ROOT = Path.cwd()
    DERIVED = ROOT / "dataset" / "derived"
    DERIVED.mkdir(parents=True, exist_ok=True)
    SEED = 42
    K = 10
    CHUNK = 2000
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={DEVICE}  torch={torch.__version__}")
    return (
        DERIVED,
        DEVICE,
        K,
        ROOT,
        RunLog,
        SEED,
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
        """Metrics + hubness + decile shares -> runs/<tag>/ ; returns metric dict."""
        _m = metrics.evaluate_recos(reco, gt_df, K=K, catalog_size=len(item_ids_all),
                                    popularity={int(i): int(c) for i, c in zip(item_ids_all, pop_train)})
        _m["hubness_skew"] = metrics.hubness_skew(reco, K=K)
        _m.update(metrics.popularity_decile_shares(reco, pop_train, item_ids_all, K=K))
        _log = RunLog(f"val/{tag}", config, seed=SEED)
        _log.finish(_m, extra=extra)
        print(f"{tag:42s} Recall@10={_m['Recall@K']:.4f} MAP@10={_m['MAP@K']:.4f} "
              f"NDCG@10={_m['NDCG@K']:.4f} Cov={_m['Coverage@K']:.3f} Nov={_m['Novelty@K']:.3f}")
        return _m


    return (
        R_train,
        cold_val_items,
        eval_users_viewed,
        item_ids_all,
        items,
        log_eval,
        pop_train,
        texts,
        train_df,
        user_ids_all,
        val_df,
    )


@app.cell(hide_code=True)
def _(
    K,
    eval_users_viewed,
    item_ids_all,
    log_eval,
    models,
    pd,
    train_df,
    val_df,
):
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
    return val_W, val_users, val_viewed


@app.cell(hide_code=True)
def _(ROOT, json, pd):
    # Aggregate every logged val run into one table + draft report.
    _run_rows = []
    for _p in sorted(ROOT.glob("runs/val/**/*.json")):
        if _p.name != "metrics.json":
            continue
        _m = json.loads(_p.read_text(encoding="utf-8"))
        _cfg = json.loads((_p.parent / "config.yaml").read_text(encoding="utf-8"))
        _run_rows.append({"run": _p.parent.relative_to(ROOT).as_posix(),
                          "model": _cfg.get("model"), **_m})
    summary_table = pd.DataFrame(_run_rows).sort_values("Recall@K", ascending=False)
    summary_table.to_csv(ROOT / "reports" / "val_summary.csv", index=False)
    print(summary_table[["run", "model", "Recall@K", "MAP@K", "NDCG@K", "Coverage@K",
                         "Novelty@K", "hubness_skew"]].to_string(index=False))
    print("\nSTOP-GATE: test is untouched. Human approval needed before any test run.")


@app.cell(hide_code=True)
def _(
    DERIVED,
    DEVICE,
    K,
    R_train,
    gc,
    item_ids_all,
    items,
    log_eval,
    models,
    pd,
    pop_train,
    textmod,
    texts,
    torch,
    val_W,
    val_df,
    val_users,
    val_viewed,
):
    MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    units_none = textmod.build_units(items, texts, informativeness="none", max_reviews=5)
    units_strict = textmod.build_units(items, texts, informativeness="strict", max_reviews=5)
    print(f"units none: {sum(len(v) for v in units_none.values())} "
          f"(items with reviews: {sum(1 for v in units_none.values() if len(v) > 1)})")
    print(f"units strict: {sum(len(v) for v in units_strict.values())}")
    print(f"sentiment in texts_sample: {texts['sentiment'].value_counts().to_dict()}")

    emb_none, rep_none = textmod.encode_units(units_none, item_ids_all, MODEL_NAME,
                                              DERIVED / "emb_units", device=DEVICE, max_len=128)
    emb_strict, rep_strict = textmod.encode_units(units_strict, item_ids_all, MODEL_NAME,
                                                  DERIVED / "emb_units", device=DEVICE, max_len=128)
    print("none:", {k: rep_none[k] for k in ("from_cache", "chunk_rate", "n_units", "n_chunks")})
    print("strict:", {k: rep_strict[k] for k in ("from_cache", "chunk_rate", "n_units", "n_chunks")})

    text_results = {}
    for _emb_name, _emb in [("none", emb_none), ("strict", emb_strict)]:
        for _mode in ["mean", "max", "sum"]:
            for _center in [False, True]:
                _name = f"text_{_emb_name}_{_mode}_center{int(_center)}"
                _model = models.TransformerContent(mode=_mode, center=_center).fit(
                    _emb, R_train, pop_train)
                _reco = _model.recommend(val_users, val_viewed, item_ids_all, val_W, k=K)
                text_results[_name] = log_eval(
                    _name, {"model": "transformer", "units": _emb_name, "mode": _mode,
                            "center": _center, "max_len": 128}, _reco, val_df)
                del _model
                gc.collect()
                torch.cuda.empty_cache()
    text_results = pd.DataFrame(text_results).T
    text_results

    return (emb_none,)


@app.cell(hide_code=True)
def _(
    DEVICE,
    K,
    R_train,
    RunLog,
    SEED,
    cold_val_items,
    emb_none,
    gc,
    item_ids_all,
    metrics,
    models,
    pd,
    pop_train,
    torch,
    train_df,
    user_ids_all,
    val_W,
    val_df,
    val_users,
    val_viewed,
):
    # Cold protocol (D8): mixed (all ground truth) vs cold-only (only cold items
    # count as relevant). CF models must score 0 on cold items by construction.
    val_cold_gt = val_df[val_df["item_id"].isin(cold_val_items)]
    print(f"cold-only GT: {len(val_cold_gt)} views, {val_cold_gt['user_id'].nunique()} users")

    cold_results = {}
    _cold_models = [
        ("popular_all", models.Popular(mode="all").fit(train_df, item_ids_all),
         lambda m: m.recommend(val_users, val_viewed, item_ids_all, k=K)),
        ("ials_base", models.IALSModel(factors=64, alpha=10.0, reg=0.1, iterations=12,
                                       device=DEVICE, seed=SEED).fit(R_train, item_ids_all, user_ids_all),
         lambda m: m.recommend(val_users, val_viewed, item_ids_all, k=K)),
        ("knn_base", models.ItemKNN(neighbors=100, asym=0.5, shrinkage=0.0, device=DEVICE)
         .fit(R_train, pop_train),
         lambda m: m.recommend(val_users, val_viewed, item_ids_all, val_viewed, k=K)),
        ("ease_lam1000", models.EASER(lam=1000.0, device=DEVICE).fit(R_train),
         lambda m: m.recommend(val_users, val_viewed, item_ids_all, val_viewed, k=K)),
        # Content model is the only one that can score cold items (they have
        # embeddings from reviews/metadata even with zero train views).
        ("text_mean", models.TransformerContent(mode="mean", center=False)
         .fit(emb_none, R_train, pop_train),
         lambda m: m.recommend(val_users, val_viewed, item_ids_all, val_W, k=K)),
    ]
    for _name, _model, _rec in _cold_models:
        _reco = _rec(_model)
        _cold_reco = _reco[_reco["item_id"].isin(cold_val_items)]
        print(f"{_name}: cold items in top-10: {_cold_reco.shape[0]} (expect 0 for CF)")
        _m = metrics.evaluate_recos(_reco, val_cold_gt, K=K, catalog_size=len(item_ids_all),
                                    popularity={int(i): int(c) for i, c in zip(item_ids_all, pop_train)})
        _log = RunLog(f"val/cold_only/{_name}", {"model": _name, "protocol": "cold_only"}, seed=SEED)
        _log.finish(_m)
        cold_results[_name] = _m
        del _model
        gc.collect()
        torch.cuda.empty_cache()
    cold_results = pd.DataFrame(cold_results).T
    cold_results

    return


if __name__ == "__main__":
    app.run()
