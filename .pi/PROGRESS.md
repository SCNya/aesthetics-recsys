# PROGRESS — Aesthetics recsys

State-management file. Update after every completed step. First thing after
any context compaction: read this file.

## Current goal

Transformer + NLP recommendation pipeline (marimo notebooks, **only** via
`marimo pair` / Code Mode — never edit the `.py` file directly while the
notebook is running), on the finished dataset in `dataset/`.

**Active: `plan_part2.py`** (instruction: `plan_part2.md`, phases A2–G2).
Server `http://127.0.0.1:2718`, current notebook id `nb-d8bq8fpk8gw1gnhk`
(re-check with `marimo pair list` — ids change on server restart).
**HARD STOP: before encoder training (E2, `tools/plan2_cells/train_encoder.py`)
ask the human — they run training themselves. Cell is prepared, not run.**
Phases F2/G2 prepared, not run. Test untouched (STOP-GATE, G-TEST only).

Server: `http://127.0.0.1:2718` — current notebook id is not stable across
sessions; check with `marimo pair list`. Python 3.15, `.venv`,
RTX 5070 (sm_120), torch 2.16.0+cu132.

## Architecture decisions

- **Splits.** Interactions: positive = `total_dur >= 300s`; last 7 days
  (`split_date = max(last_watch_dt) - 7d` = 2021-08-15) are the test,
  warm users only. Reviews: only `split == train` from
  `dataset/split_config.json` (date < 2021-08-06) — strictly before the
  interaction test window. `texts_sample.parquet` contains only train
  (verified: 120,616 rows, all train).
- **ID models.** Popular, ItemKNN (cosine on binary train matrix, top-100
  neighbours), iALS (Hu, Koren, Volinsky 2008) in batched torch ALS on GPU
  (factors=32, alpha=10, reg=0.1, iters=8) — no `implicit` library
  (no cp315 wheel).
- **Content models.** Item text = title + genres + description + keywords
  (Kion `items.parquet`). Review text = up to 5 freshest `text_masked`
  train reviews per `kion_item_id` (title masking avoids leakage).
  TF-IDF (20k features, sublinear) and transformer embeddings
  (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, 384-d,
  cached to `dataset/derived/item_embeddings__*.npy`). User profile =
  `watched_pct/100`-weighted mean of item vectors; exclude viewed items.
- **Hybrid.** Rank-percentile fusion of iALS and transformer-content scores
  (`HYBRID_W_IALS = 0.5`).
- **Metrics.** Recall@10, MAP@10, NDCG@10, Coverage@10, Novelty@10
  (1/log2(2 + train popularity)), averaged per user.
- **Marimo rules.** One public name per cell; loop vars are `_`-private.
  `ctx.run_cell` only queues — cells execute after the `async with` block
  exits; poll statuses in a separate `pair execute` call. `CellError` has
  `.kind` / `.msg`, no `.type`. Cell API: `.output`, `.console_outputs`,
  `.status`, `.errors`. Use `= None` + `gc.collect()` after heavy cells;
  `torch.cuda.empty_cache()` after GPU work.

## Status

- [x] Environment: uv project (`pyproject.toml`, `uv.lock`, 113 packages),
      torch cu132 on RTX 5070, `ipython` present (required by
      `sentence_transformers` import chain)
- [x] `nlp_recsys.py`: 15 cells (intro, setup, load_data, split, metrics,
      popular, itemknn, ials, tfidf, embeddings, transformer_content,
      hybrid, evaluation, demo, next_steps) — all run clean
- [x] Public repo: https://github.com/SCNya/aesthetics-recsys
      (`dataset/`, `Seminar_*.ipynb`, assignment PDF excluded via
      `.gitignore`)

## plan_part2 work (in progress)

- [x] Harness repairs (N1/N3/N6): `build_units` filters split/date
      (REVIEW_TRAIN_END=2021-08-06, seeded ≤8 reviews); iALS `reg_scaled`
      implemented; `build_value_matrix` (pct/logdur confidence sources);
      `evaluate_recos(return_per_user=True)`, `paired_bootstrap`,
      `slice_metrics`; `RunLog.finish(per_user=...)` -> per_user.parquet.
- [x] `src/baselines.py` (TF-IDF, BM25, genre-profile, random),
      `src/itemlevel.py` (universe/folds/LIFT/COS/PPMI-SVD),
      `src/pairs.py`, `src/encoder.py` (rung-1 projector + symmetric InfoNCE).
- [x] Tests: 9/9 green (added test_reviews_not_after_boundary,
      test_ials_confidence_uses_watched_pct, bootstrap, per-user).
- [x] `plan_part2.py` scaffolded on 2718 (setup, data built; experiment
      cells in `tools/plan2_cells/`; drivers take MARIMO_NOTEBOOK /
      PLAN_CELLS_DIR env vars). encode_units rewritten: one flattened chunk
      pass, length-sorted large batches with OOM backoff.
- [x] A2 grids done (val, K=10). Best: Popular decay tau=1 **0.2049**;
      ItemKNN n1000/a0.4/s10 **0.2002**; EASE lam=200k **0.1969**;
      iALS binary f256/a40/r100/i20/reg_scaled **0.1744-0.1755**;
      BM25 meta **0.0649**; TF-IDF meta **0.0630**; reviews HURT content
      (TF-IDF+rev 0.027, BM25+rev 0.034); genre 0.0058; random 0.0006.
      iALS: pct/logdur confidence consistently worse than binary at
      matched f/reg (pct f64 a20 0.108 vs binary f256 0.175); reg_scaled
      helps binary. Full grid t6-t19 NOT run (only t0-t5 + 5 targeted);
      enough to conclude: iALS < KNN/EASE/Popular on this data.
- [x] a2_cold done: cold pool genre 0.1532 >> text_mean 0.0870 > random 0.0644.
- [x] B2 done: tau_cf / tau_user do NOT beat plain KNN (knn_tau30 0.1985
      vs 0.2002); blends written (b2_blend_knn_pop_beta*). PopularBlend
      fixed (.toarray + vectorized z-score).
- [x] C2 done: 5 PPMI-SVD folds in runs/val/c2_ppmi_fold*_seed0.
      labels_for_fold sparse-only (no densify); _R_cf zeroing via CSC
      indptr data masking (CSR/CSC _setitem OOMs).
- [ ] D2 H1 RUNNING (nWHF, GPU SVD 15963^2 per fold; ppmi_svd now
      assembles dense on GPU from COO). Then STOP before E2 training.
      Do NOT re-run setup/data (graph cascade re-runs dependents,
      incl. E2/F2). Driver: no timeout, marker = '#' comment substring,
      poll breaks on exception/marimo-error too.
- [ ] F2 reranker needs `uv add catboost` (not installed).
- Note: `run_existing_cells._run` has NO timeout (was 1800s, killed
  iALS grid). Monitor via `runs/val/` mtimes + GPU, never kill a
  progressing cell. `gc.collect()` + `torch.cuda.empty_cache()` at
  phase-cell tops. Kernel does not reload `src/` — restart server or
  `importlib.reload` after framework edits.

## plan_part1 work (done, val-only, STOP-GATE before test)

Second notebook `plan_part1.py` (same server 2718, id `nb-9gbqnbdfj6c54q2y`);
framework in `src/` (`data`, `metrics`, `models`, `text`, `runlog`);
cell sources in `tools/plan_cells/`, drivers `tools/run_existing_cells.py`,
`tools/build_plan_cells.py`, session holder `tools/hold_session.py`.
Playbook: `plan_part1.md` (committed). Tests: `tests/test_leakage.py` (5/5).

- [x] Val window D1: train < 2021-08-08; val [2021-08-08, 2021-08-15);
      test >= 2021-08-15 (identical to published baseline). Val: 300,977
      positive views, 87,906 warm users; cold_val=154, cold_test=226 items.
- [x] iALS fix D5: RHS confidence `c = 1 + alpha*f` (notebook had `alpha*f`,
      first `src` draft had `1`); verified vs brute-force ALS in tests.
      Adaptive edge-chunk in `_als_update` (avoid `(100k, f, f)` OOM at f>=128).
      Note: `reg_scaled` flag is currently a no-op (dropped in rewrite).
- [x] Popular D6: time-decayed (tau) / last-N-days variants.
- [x] ItemKNN vectorized (block-wise top-k pruning, per-edge asym cosine).
- [x] EASE^R added. Text units + hashed cache key D2/D9/D10 in `src/text.py`
      (chunking of >128-token units pending — see below).
- [x] exp_text done. encode_units splits units into max_len token chunks
      (44,580 units → 202,317 chunks, chunk_rate 0.78, no truncation).
      Strict informativeness filter confirmed a no-op (reviews median
      2046 chars / 171 unique tokens); text variants Recall@10 0.012-0.017.
- [x] exp_cold done. Cold-only (154 items, 6,462 users): CF models score
      exactly 0 (0 cold items in any top-10); text_mean puts 2,794 cold
      items in top-10 but Recall@10 = 0.0006 — content is the only path
      to cold items, precision is near zero. Summary table generated.
- [ ] Next phases: EASE lambda > 50000; iALS alpha=20 refinement;
      SASRec; CatBoost reranker; aesthetic clusters/atlas.
- STOP-GATE: test untouched (364,264 views, >= 2021-08-15). Human approval
  needed before any test run.

## Val results (K=10; `runs/val/*/metrics.json`)

| Model | Recall@10 | MAP@10 | NDCG@10 | Coverage@10 | Novelty@10 |
|---|---|---|---|---|---|
| Popular decay tau=1 | 0.2049 | 0.0922 | 0.1329 | 0.002 | 0.068 |
| ItemKNN n500 a0.5 | 0.1923 | 0.0891 | 0.1282 | 0.532 | 0.089 |
| EASE^R lambda=50000 | 0.1905 | 0.0866 | 0.1254 | 0.153 | 0.070 |
| EASE^R lambda=10000 | 0.1715 | 0.0707 | 0.1073 | 0.199 | 0.075 |
| Popular all-time | 0.1708 | 0.0842 | 0.1175 | 0.002 | 0.064 |
| iALS f64 a20 r0.1 i12 | 0.1206 | 0.0516 | 0.0781 | 0.079 | 0.081 |
| iALS f64 a10 r0.1 i12 | 0.0945 | 0.0401 | 0.0620 | 0.059 | 0.082 |
| iALS f64 a10 pct-conf | 0.0537 | 0.0212 | 0.0348 | 0.027 | 0.083 |

Findings: D6 confirmed (decay tau=1 beats all-time by +0.034); EASE^R is
monotone in lambda up to 50000 (try larger next); pct-confidence hurts iALS;
ItemKNN val (0.192, n500) beats test (0.181, n100) — earlier 0.075 was a
`R_train`-vs-`val_viewed` bug. Hubness skew: ItemKNN ~21-25, EASE ~12-15,
Popular ~0.5, text ~10-20. Transformer content stays weak (0.017 best)
vs TF-IDF 0.064 on test — next: diagnose (profile sparsity, chunk pooling).
Text sum == mean and strict == none (both no-ops on this corpus).

## Gotchas (verified, added)

- Marimo kernel does not reload `src/` after import: `importlib.reload` in a
  scratchpad execute, or restart the session kernel (kill its PID, reconnect
  `tools/hold_session.py`). Server 2718 is the user's — never kill it.
- Headless `marimo edit` has no session until a WS client connects
  (`tools/hold_session.py` holds `/ws?session_id=...&file=...`).
- Running one cell auto-runs stale dependents (whole cascade) — queue
  drivers must tolerate this; heavy cascades exhaust RAM (16 GiB) and
  OOM later cells. Keep cells' locals `_`-private and `del`/`= None` +
  `gc.collect()` + `torch.cuda.empty_cache()` after heavy fits.
- `run_existing_cells.py` status check: `run_cell` returns OK only when
  the second execute prints `STATUS idle`.

## Results (K=10, test: 229,165 views, 92,532 warm users)

| Model | Recall@10 | MAP@10 | NDCG@10 | Coverage@10 | Novelty@10 |
|---|---|---|---|---|---|
| ItemKNN | 0.1811 | 0.0837 | 0.1208 | 0.546 | 0.089 |
| Popular | 0.1475 | 0.0626 | 0.0933 | 0.0006 | 0.062 |
| iALS | 0.1163 | 0.0481 | 0.0743 | 0.036 | 0.077 |
| TF-IDF | 0.0640 | 0.0184 | 0.0329 | 0.811 | 0.227 |
| Hybrid (iALS+Transformer, w=0.5) | 0.0348 | 0.0139 | 0.0229 | 0.147 | 0.095 |
| Transformer (MiniLM-L12) | 0.0050 | 0.0022 | 0.0034 | 0.718 | 0.372 |

Notes: every model builds 925,320 recommendation rows (92,532 × 10).
Embedding cache: `dataset/derived/item_embeddings__*.npy` (15,963 × 384).
Demo user (id 3, 19 train views) got 0/5 top-5 hits for all models —
7-day test window, most users have 1 test view.

## Gotchas (verified)

- Queue cells with a detached process (`run_existing_cells.py` / `Start-Process`);
  a `pair execute` client that times out while a cell is running
  interrupts that cell (`KeyboardInterrupt` → dependents `cancelled`).
- `SentenceTransformer(..., local_files_only=True)` — model is cached;
  avoid the online check.
- scipy: sparse `@` dense ndarray returns ndarray (no `.toarray()`);
  `np.asarray(sparse > 0)` is a 0-d object array — use `.toarray() > 0`.
- `evaluate_recos` is vectorized (groupby/cumsum), no per-user Python loop.
- `uv sync` needs `[tool.uv] package = false`; HF downloads are flaky.
- Disk: ~55 GB free on C:; `dataset/kinopoisk` alone is 6.8 GB.
