# PROGRESS — Aesthetics recsys

State-management file. Update after every completed step. First thing after
any context compaction: read this file.

## Current goal

Transformer + NLP recommendation pipeline in `nlp_recsys.py` (marimo
notebook, **only** via `marimo pair` / Code Mode — never edit the `.py`
file directly while the notebook is running), on the finished dataset in
`dataset/`.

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

## Next iteration (open)

- [ ] Investigate transformer-content weakness (Recall@10 0.005 vs TF-IDF
      0.064) — hypotheses: mean profile over median 2 train views/user,
      genre-heavy metadata, reviews appended unweighted
- [ ] Tune iALS (Recall@10 0.116, below Popular 0.148) — alpha/reg/iters/factors
- [ ] SASRec on `last_watch_dt`
- [ ] CatBoost reranker over Popular / ItemKNN / iALS / Transformer
- [ ] Aesthetic clusters from review embeddings + atlas, LLM zero-shot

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

- Queue cells with a detached process (`queue_cells.py`, `Start-Process`);
  a `pair execute` client that times out while a cell is running
  interrupts that cell (`KeyboardInterrupt` → dependents `cancelled`).
- `SentenceTransformer(..., local_files_only=True)` — model is cached;
  avoid the online check.
- scipy: sparse `@` dense ndarray returns ndarray (no `.toarray()`);
  `np.asarray(sparse > 0)` is a 0-d object array — use `.toarray() > 0`.
- `evaluate_recos` is vectorized (groupby/cumsum), no per-user Python loop.
- `uv sync` needs `[tool.uv] package = false`; HF downloads are flaky.
- Disk: ~55 GB free on C:; `dataset/kinopoisk` alone is 6.8 GB.
