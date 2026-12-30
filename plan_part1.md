# AGENT_PLAN.md — Metric recovery and bug-fix playbook

**Audience:** the long-running coding agent working in `aesthetics-recsys`.
**Companion documents:** the assignment PDF (stages 0–8, gates G1–G4) and `.pi/PROGRESS.md`.
**Scope of this file:** raise the metrics from the current baseline table, fix the known defects,
and use the RTX 5070 (12 GB) for several hours of *useful* training. It does not replace the
assignment; where the two conflict, the assignment's rules (leakage, privacy, no-novelty claims,
only logged numbers) win.

---

## 0. Operating rules (read before every session)

1. **Read state first.** Read `.pi/PROGRESS.md` and, if present, `STATUS.md`. After every completed
   task update both and append to `CHANGELOG.md`.
2. **Phases are sequential.** Each phase ends with a report in `reports/` and a `STOP-GATE`.
   At a STOP-GATE write the results and open questions, then wait for the human.
3. **Training is never run inside marimo.** Long jobs are scripts (`uv run python -m src.<module> --config configs/<name>.yaml`)
   with checkpoints and `--resume`. The marimo notebook is for viewing results only. The marimo kernel is known to die
   and lose state (see PROGRESS.md).
4. **Every number in a report comes from a logged run**: `runs/<run_id>/` with `config.yaml`, git commit hash, seed,
   `metrics.json`, wall time and peak GPU memory (`torch.cuda.max_memory_allocated`). No hand-typed numbers.
5. **Never tune on test.** Hyperparameters, thresholds, filters and fusion weights are chosen on the validation window
   only. Each final configuration is evaluated on test **once**; every test evaluation is appended to
   `runs/test_evals.jsonl`. A second test evaluation of the same model family needs a written reason.
6. **Negative results are results.** Record them with the same care as positive ones.
7. **Estimate before running.** Before any job expected to take more than 10 minutes, run a 100-step smoke, extrapolate,
   and write the estimate into the run's log. If the estimate exceeds 45 minutes, the job must have checkpoint/resume.
   If it does not fit the Kaggle/Colab quotas, do not start it without asking.
8. **Privacy.** Hashed author IDs only (salt from the environment). No raw review text, nicknames or Drive links
   in the repository or in published reports. Only code and aggregates are public.
9. **Scope constraints from the assignment still apply:** the film is the modeling unit (no trainable user or author
   vectors; a user's taste is computed from film vectors); no generated IDs and no "LLM answers item ID";
   LLM only as a baseline or optional enrichment; Russian-language data only; do not claim novelty.

---

## 1. Where we are

Test: last 7 days of Kion (`split_date = 2021-08-15`), 92,532 warm users, 229,165 views, K=10.
Median train history is about 2 views per user, so most test users have 1 target item.

| Model | Recall@10 | MAP@10 | NDCG@10 | Coverage | Novelty |
|---|---|---|---|---|---|
| ItemKNN | 0.1811 | 0.0837 | 0.1208 | 0.546 | 0.089 |
| Popular | 0.1475 | 0.0626 | 0.0933 | 0.0006 | 0.062 |
| iALS | 0.1163 | 0.0481 | 0.0743 | 0.036 | 0.077 |
| TF-IDF | 0.0640 | 0.0184 | 0.0329 | 0.811 | 0.227 |
| Hybrid (iALS + Transformer, w=0.5) | 0.0348 | 0.0139 | 0.0229 | 0.147 | 0.095 |
| Transformer (MiniLM-L12) | 0.0050 | 0.0022 | 0.0034 | 0.718 | 0.372 |

**Interpretation the agent must keep in mind:**

- On warm items and a one-week test, collaborative models are expected to win. The text model is **not** expected to beat
  ItemKNN on overall Recall. Its job is (a) cold films, where CF scores nothing, (b) being a feature or a blended
  similarity inside a hybrid, (c) interpretable latent aesthetic factors.
- The cold-film evaluation required by H1 does not exist in the repo yet. Building it is the first priority.
- The Transformer result (0.005 against 0.064 for TF-IDF on the same profile pipeline) is a defect signature, not a
  property of text models. See D2, D3.
- The hybrid being worse than both of its components is a fusion defect. See D4.

---

## 2. Defect register

Each defect has: where, symptom, fix, and a check that proves the fix. Work through them in the order given in
section 3 (phases), not in numeric order.

### D1 — No validation window; tuning would hit test
- **Where:** `nlp_recsys.py`, cell `split`. Only train and test exist.
- **Fix:** add a validation window and a tuning/final mode (see A1).
- **Check:** `tests/test_leakage.py::test_val_window_disjoint_from_test`; no function that takes `test_*` arguments
  is called from any tuning script.

### D2 — Text is truncated before the reviews are seen
- **Where:** cell `embeddings`. The document is `title. genres. description keywords Отзывы: <reviews>`.
  `paraphrase-multilingual-MiniLM-L12-v2` has `max_seq_length = 128` tokens, so the tail is cut and the reviews
  are likely never encoded.
- **Fix:** encode text *units* separately (description; each review; each critic review) and pool afterwards (C1, C2).
  Log `model.max_seq_length` and the share of units truncated; fail loudly if more than 5% are truncated.
- **Check:** `reports/text_coverage.md` lists, per encoder, `max_len`, truncation rate, units per film.

### D3 — Anisotropy and hubness in the embedding space (hypothesis, verify)
- **Symptom:** Recall 0.005 with Coverage 0.72 and the highest Novelty (0.37). The model recommends obscure films that
  sit near the global mean direction, not films people actually watch.
- **Fix candidates (choose on val, fit on non-cold films only):** mean-centering; PCA-whitening to 128 or 256 dims;
  removing the top 1–3 principal components. Also try max-similarity scoring (`score(u,j) = max_i w_i·sim(i,j)`)
  and a sum of per-item similarities instead of a single mean profile.
- **Check:** log hubness (skewness of the k-occurrence distribution, k=10) before and after; log the popularity
  decile distribution of recommended films. Hubness skew must drop and the share of recommendations from the
  top popularity deciles must rise.

### D4 — Hybrid fusion destroys the stronger signal
- **Where:** cell `hybrid`. Rank-percentile over all ~16k films with weight 0.5 gives a near-noise content signal an
  equal vote.
- **Fix:** tune the weight on val with a grid that includes 0 and 1; normalise scores per user on the top-N candidate
  set (z-score or min-max over top-200), not over the full catalogue; better, blend *item similarities*
  (`sim = λ·sim_cf + (1−λ)·sim_text`) or move to the reranker (phase F).
- **Check:** on val, hybrid ≥ max(component) for the chosen weight. If the best weight is 0, say so in the report.

### D5 — iALS under-tuned, small implementation deviation
- **Where:** cell `ials`. 32 factors, alpha 10, reg 0.1 (unscaled), 8 iterations, no validation.
  The right-hand side uses `alpha·Σq` while the standard confidence `c = 1 + alpha` gives `(1+alpha)·Σq`.
  The effect is small, but fix it so the model matches the reference formulation.
- **Fix:** correct `b`; grid on val: factors {64, 128, 256}, alpha {1, 5, 20, 40}, reg {0.01, 0.1, 1.0}, optional
  reg scaled by row interaction count; iterate until val plateaus (check every 2 iterations, up to 20); try confidence
  from `watched_pct` (`c = 1 + alpha·f`, `f ∈ {1, pct/100, log1p(dur)}`). Cap the search at 30 trials; log all.
- **Check:** unit test that compares the torch ALS against a brute-force numpy ALS on a 1k×500 synthetic matrix
  (same factors up to tolerance). Expected ordering after tuning: iALS ≥ Popular on val. If not, stop and investigate
  the implementation before tuning further.

### D6 — Popularity baseline ignores time
- **Fix:** add time-decayed popularity `score_i = Σ exp(−(T − t)/τ)` with τ ∈ {1, 3, 7, 14, 30} days, and a
  "last-N-days" variant. Keep the original all-time Popular as the reference row.
- **Check:** report both; decayed popularity is expected to beat all-time popularity on a one-week test.

### D7 — ItemKNN is strong but untuned and slow to build
- **Fix:** neighbours {100, 200, 500}; asymmetric cosine `co / (pop_i^a · pop_j^(1−a))`, a ∈ {0.2, 0.5, 0.8};
  BM25 / TF-IDF reweighting of the user–item matrix; shrinkage {0, 10, 50}; down-weight heavy users (`1/log(1+n)`);
  recency decay and `watched_pct` weights on the user's history. Replace the Python `lil` top-k loop with a vectorised
  torch `topk` over row chunks.
- **Add EASE^R** (Steck 2019). The catalogue has ~16k films, so the dense item×item Gram matrix is about 1 GB in fp32
  and the closed-form solve fits on the 5070. Grid λ on val. This is often the strongest linear baseline here.
- **Check:** tuned ItemKNN ≥ original ItemKNN on val; EASE^R reported as its own row.

### D8 — No cold-film evaluation (the point of H1)
- **Fix:** implement the cold protocols in A2 and the slices in A3.
- **Check:** CF models show Recall 0 on cold targets in mixed mode (this validates the harness).

### D9 — Review corpus does not match the assignment
- **Where:** cell `load_data`. `review_text_by_item` takes the 5 freshest train reviews of **any** sentiment, no
  informativeness filter, 500 characters each. The assignment's corpus is **positive** reviews (plus description and
  critic reviews), with negative/neutral reviews used only for the H2 ablation and as hard negatives.
- **Fix:** filter on `sentiment == "POSITIVE"` (verify that the column exists in `texts_sample.parquet`; if the
  column has another name or casing, document it) and/or a high `author_score`; apply the informativeness filter
  (length, unique non-stopword lemmas via pymorphy3, boilerplate and duplicates) in modes `none | soft | strict`.
  Until the human's manual labels exist, run `none` and a length-based `strict`, and record which one each run used.
  Do not include critic reviews unless `STATUS.md` records the human's decision to include them.
- **Check:** `reports/text_coverage.md` gives, per film: number of positive informative train texts, share of films with
  ≥1 and ≥2 such texts, and the film-count curve at 0/1/2/5/all reviews.

### D10 — Embedding cache is keyed only by model name
- **Where:** `EMB_CACHE` in the setup block. Changing the input text, fields, `max_len` or pooling silently reuses
  stale embeddings.
- **Fix:** key every cache file by a hash of `(model name, field, max_len, prefix, pooling, hash of the text units)`.
  Store a sidecar `.json` with these fields.
- **Check:** a test that changes one text and asserts a different cache key.

### D11 — Twins and canonical IDs
- **Where:** `items.parquet` has 15,963 rows while the assignment's catalogue is 15,706 films, and the collector uses
  `canonical_kp_id` for catalogue twins. If one twin is held out as cold and the other trains, the cold claim is false.
- **Fix:** all cold holdouts, pair building and evaluation group by canonical film. Log the item count after grouping.
- **Check:** `tests/test_leakage.py::test_cold_twins_not_in_train`.

### D12 — Repository does not match the assignment structure
- Missing: `tests/test_leakage.py`, `reports/`, `STATUS.md`, `CHANGELOG.md`, `configs/*.yaml`, cost table.
- `scripts/drive_manifest.json` contains Google Drive folder IDs and URLs and is in a public repo. Ask the human to
  confirm the Drive sharing settings, and whether to keep the file in the repo.
- `build_nb.py`, `run_nb.py`, `queue_cells.py`: move to `tools/legacy/` (ask before deleting).
- Keep the existing `scripts/test_*.py` collector tests green (`uv run pytest scripts`).

---
