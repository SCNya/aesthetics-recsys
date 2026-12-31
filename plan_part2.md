# plan_part2.md — From repaired baselines to a trained text encoder

**Audience:** the long-running coding agent in `aesthetics-recsys`.
**Builds on:** `plan_part1.md` (D1–D12), the assignment PDF (stages 0–8, gates G1–G4), `STATUS.md`,
`.pi/PROGRESS.md`. Rules of `plan_part1.md` section 0 still apply unless amended in section 1 below.
**Goal of this part:** (1) repair the evaluation harness so conclusions can be trusted, (2) lift the collaborative
baselines with the one lever the data clearly shows (time), (3) build the measuring stick that H1 actually needs
(cold-film / item-item retrieval), (4) **spend several GPU hours training the text encoder**, which has not been done
yet, (5) combine everything in a reranker.

---

## 0. State after commit `8360c9e` (what the agent must take as given)

Validation window: train < 2021-08-08, val [2021-08-08, 2021-08-15), 87,906 warm users, 300,977 positive views.
Test (>= 2021-08-15) is untouched. Reviewed items: 7,651 of 15,963 (48%); `texts_sample` has 120,616 reviews, all POSITIVE.

| Val, K=10 | Recall | NDCG | Comment |
|---|---|---|---|
| Popular, decay τ=1 day | **0.2049** | 0.1329 | best single model; τ=1 is the smallest value tried |
| ItemKNN n=500, a=0.5 | 0.1923 | 0.1282 | no time weighting |
| EASE^R λ=50000 | 0.1905 | 0.1254 | rising monotonically; 50000 is the largest λ tried |
| iALS f64 α20 reg0.1 | 0.1206 | 0.0781 | rising with α; 20 is the largest tried |
| Text (MiniLM, `max`, no centering) | 0.0166 | 0.0118 | far below everything else |
| Natural-cold only (154 items): CF | 0.0 | 0.0 | by construction |
| Natural-cold only: text (mixed pool) | 0.0006 | 0.0002 | uninformative, see N4 |

**Interpretation to keep:** on this data the week-ahead target is dominated by *recency*. Every CF model above is trained
on five months of unweighted history and loses to "what was popular yesterday". Content models are not expected to win
warm-user Recall; they matter for cold films, for blending, and for interpretability.

### New findings (N1–N7, N9) — fix before drawing conclusions

- **N1 — "pct-confidence hurts" is an experiment bug, not a finding.** `exp_ials.py` fits with `R_train` (binary,
  `data == 1`) and `confidence="pct"`, so `f = 1/100` and every confidence is about 1.1. The model had almost no signal.
  Retract the conclusion. Rerun with a matrix whose `.data` holds raw `watched_pct` (and `logdur`), add a unit test that
  the confidence array differs from the binary one.
- **N2 — Grids hit their boundaries.** EASE λ (max tried 5e4), iALS α (max 20), Popular τ (min 1 day; `last_watch_dt` has
  day resolution, so τ<1 is meaningless, use `last_days ∈ {1,2,3}` instead). iALS `reg` 0.1 vs 1.0 gives identical
  results, so reg is irrelevant at that scale; f=128 being worse than f=64 points to under-regularisation. Rule: if the
  best configuration sits on the edge of a grid, extend the grid before reporting it.
- **N3 — Possible review leakage in `src/text.py::build_units`.** It filters `sentiment == "POSITIVE"` but not
  `split == "train"` or review date. `texts_sample` carries a `split` column (see `scripts/kp_collect/split_config.py`);
  reviews dated on or after the val boundary must never reach val/test runs. Verify, filter, and add
  `tests/test_leakage.py::test_reviews_not_after_boundary`. The notebook `nlp_recsys.py` did filter `split == train`.
- **N4 — The cold protocol is too thin.** Only *natural* cold items exist (154 val, 226 test) and only the mixed-catalogue
  mode is computed, where 154 cold films compete with ~15k warm ones (a random scorer gets about 0.001). Missing: pool
  mode (rank only within cold items, where random Recall@10 is about 10/154 = 0.065), a random item holdout with enough
  items to have statistical power, and the number of cold items that actually have reviews.
- **N5 — Missing baselines on val:** TF-IDF/BM25 on metadata and on metadata+reviews, genre-profile, and
  Popular+CF blends. The `plan_part1.md` acceptance criterion "text ≥ TF-IDF on val" cannot be checked.
- **N6 — No uncertainty.** `evaluate_recos` computes per-user metrics and returns only means. Return and persist the
  per-user frame (`runs/<run>/per_user.parquet`) so paired bootstrap CIs and slices are possible.
- **N7 — Text encoding is slow and narrow.** `encode_units` calls `model.encode` once per item (≈16k tiny calls over
  202,317 chunks), tokenises everything twice, and only MiniLM has been run. `max_reviews=5` takes the *freshest* five
  reviews, which is arbitrary. `strict` is a verified no-op on this corpus (median review length 2,046 characters),
  and `sum ≡ mean` for ranking. Drop those duplicate variants from future grids.
- **N9 — Stale documents.** `STATUS.md` and `reports/phase_a.md` still say ItemKNN/EASE/text/cold are "pending".
  Refresh them from `reports/val_summary.csv` in the first task.

---

## 1. Rule amendments

1. **Workflow stays as before:** experiments run as marimo cells (`tools/plan_cells/*.py`, `plan_*.py` notebooks). Keep the logic in `src/` and the cells thin, so the same code can be reused later. Each run writes `runs/<split>/<tag>/{config.yaml,metrics.json,per_user.parquet}` through `RunLog`. After editing `src/`, restart the notebook server (it does not reload imports).
2. **Every ranking metric run saves per-user results.** Reports show mean and 95% paired-bootstrap CI
   (1,000 resamples over users, or over items for item-level evaluations).
3. **Slices are mandatory** for user-level tables: history length {1, 2–4, 5+}; target popularity tercile (train views);
   cold vs warm target.
4. **Grid edge rule** (N2). **Duplicate-variant rule** (N7): do not re-run configurations that are provably identical.
5. **Reports refresh.** After each phase update `STATUS.md`, `CHANGELOG.md` and the phase report. A report may not
   contain a sentence like "pending" for something that has already been run.
6. **Test is run only at G-TEST** (section 9), once per frozen configuration, after human approval.
7. **Estimate before every job** over 10 minutes (100-step smoke, extrapolate, log). Jobs over 45 minutes need
   checkpoint and resume support.

---

## 2. Phase A2 — repair the harness (P0, no GPU training needed)

Done when every item below has a test or a report line.

- **A2.1 Review-leakage check (N3).** In `build_units` keep only rows with `split == "train"` (or `date <` the review
  train boundary from `split_config.json`). Log how many review rows were dropped. Test with a synthetic frame.
- **A2.2 Per-user metrics and CIs (N6).** Extend `src/metrics.py`: `evaluate_recos(..., return_per_user=True)`,
  `paired_bootstrap(a, b, n=1000)`, `slice_metrics(per_user, slices)`. `log_eval` persists `per_user.parquet`.
- **A2.3 Re-run the invalid or edge grids (N1, N2).**
  - iALS: factors {64, 128, 256}; α {20, 40, 80, 160}; reg {1, 10, 100, 1000}, plus reg scaled by per-row interaction
    count (implement it, or remove the flag); confidence {binary, pct (fixed), logdur}; iterations {12, 20}.
    ≤ 30 trials, random search, all logged. Add the test of N1.
  - EASE^R: λ {1e5, 2e5, 5e5, 1e6}.
  - ItemKNN: neighbours {500, 1000}; asym {0.4, 0.5, 0.6}; shrinkage {0, 10}; note that val ItemKNN is flat in
    neighbours above 200, so do not spend more here before B2.
  - Popular: add `last_days ∈ {1, 2, 3}`; keep τ ∈ {1, 3, 7}.
- **A2.4 Missing baselines (N5).** On val, with the same per-user outputs: TF-IDF on metadata, TF-IDF on
  metadata + reviews, BM25, genre-profile (Jaccard of genre sets, weighted by `watched_pct`), random.
- **A2.5 Faster, more honest text encoding (N7).** Rewrite `encode_units`:
  flatten all chunks of all items once, tokenise once, sort by length, encode in large batches (start at 256, back off on
  OOM), then pool back per item with `index_add_`. Log time and peak memory. Pre-download every model into the local HF
  cache (the code uses `local_files_only=True`), and write the download step into the README. Replace `max_reviews=5`
  freshest by a deterministic seeded sample of up to 8 reviews per item (record the seed).
- **A2.6 Cold-protocol upgrade (N4)** — implement in `src/data.py`, see section 4.2 for the item-level holdout, and add:
  - `cold_pool` evaluation (candidates = cold items only), with random and genre baselines;
  - a report of how many natural-cold val/test items have ≥1 review, and ≥2.
- **A2.7 Docs (N9).** Refresh `STATUS.md`, `reports/phase_a.md`, `CHANGELOG.md`; correct the statement that the first
  ItemKNN run was "0.075 invalid" if a clean rerun exists.

Tests to add: `test_reviews_not_after_boundary`, `test_ials_confidence_uses_watched_pct`,
`test_bootstrap_ci_covers_known_difference` (synthetic), `test_encode_batching_matches_per_item` (tiny model or mock).

---

## 3. Phase B2 — time-aware collaborative baselines (largest cheap gain)

Evidence: τ=1-day Popular beats three tuned-looking CF models. The CF matrices still treat a view from March like a
view from yesterday.

- **B2.1 Time-weighted training matrix.** Interaction weight `w = exp(−(T_fit − t)/τ_cf)`, τ_cf ∈ {3, 7, 14, 30, 60} days,
  times optional `watched_pct` factor. Use it in ItemKNN (weighted co-occurrence), EASE^R (weighted Gram), iALS
  (confidence `1 + α·w`).
- **B2.2 Recency-weighted user history.** At scoring time, weight each history item by `exp(−Δt/τ_user)`,
  τ_user ∈ {3, 7, 14, 30, ∞}; also a "last item only" variant. Most val users have one or two history items, so this
  is close to item-to-item prediction from the latest view.
- **B2.3 Popularity prior blend.** `score = z(cf_score) + β·z(pop_decay)`, z-scored per user over the top-200
  candidates of the CF model, β ∈ {0, 0.25, 0.5, 1, 2}. Report β=0 and the pure-popular endpoint.
- **B2.4 Item age.** Add `days_since_first_positive_view` as a candidate feature for section 8.
- **B2.5 Decision rule.** Report the best tuned model per family, its CI against Popular-decay, and per-slice results.
  If no CF variant beats Popular-decay (0.205) with a CI that excludes zero, say so; the blend (B2.3) then becomes the
  warm-user reference.
- **B2.6 Final-fit protocol (write it down now, use it at G-TEST).** Hyperparameters, including τ values, are chosen on
  val; for the test run, refit on train + val (≤ 2021-08-15) with the same hyperparameters. Review cutoff stays at the
  train boundary unless the human decides otherwise.

Gate **G-B2:** write `reports/baselines_v2.md` (val table with CIs and slices, retractions of N1) and stop for the human.

---

## 4. Phase C2 — the item-level measuring stick and the frozen-encoder survey

User-level Recall on a one-week window cannot answer H1: only 154 val / 226 test natural-cold films exist and about
half have no reviews. The assignment's own first evaluation ("film text → co-highly-watched films") is item-level, so
build it now and use it as the primary metric for every text model.

### 4.1 Universe, folds, labels
- **Universe U:** items with ≥ `MIN_SUPPORT = 30` positive train views (label reliability). Log |U| and the share with
  ≥1 review.
- **Item folds:** 5 folds over U, stratified by (`has_reviews` × popularity tercile). Three fold assignments
  (`fold_seed ∈ {0, 1, 2}`) for cheap experiments (frozen encoders, ridge). One fixed assignment (`fold_seed = 0`,
  fold 0 = 20% of U) for expensive fine-tuning.
- **Cross-fitting:** for held-out fold F, every model that learns from interactions (target CF embedding, ALS, pairs for
  the encoder) is fitted on `R_train` with the columns of F set to zero. The held-out films' own interactions are used
  **only** to compute labels.
- **Labels for h ∈ F** (computed from the full `R_train`, candidates = U \ F):
  - `LIFT`: among j with ≥5 co-viewers, top-20 by smoothed lift `log(co·N / (pop_h·pop_j))`. Popularity-debiased.
  - `COS`: top-20 by cosine of the item columns. Popularity-heavy.
  - `AUTHOR` (secondary): partners of h in the Kinopoisk author pairs that lie in U \ F. Report n.
- **Metrics per held-out item** (saved, so bootstrap is over items): HitRate@10, Recall@20, NDCG@20, MRR.

### 4.2 Natural-cold protocols (keep both, they answer different questions)
- **Mixed:** as now (kept for continuity, expect near zero).
- **Pool:** candidates = natural-cold items only (val: 154, test: 226). User profile from warm history,
  score = cosine to the cold film's text vector. Baselines: random (≈0.065 Recall@10 at 154 items), genre-Jaccard,
  TF-IDF. Report separately for cold items with ≥1 review and without.

### 4.3 Reference rows (same harness, same folds)
random; popularity prior; genre-Jaccard; TF-IDF(metadata); TF-IDF(metadata + reviews); BM25. Optional **CF-with-n-views
curve:** build h's neighbours from only n randomly chosen users who watched it, n ∈ {1, 5, 20, 100}; the point where
this curve crosses a text model reads as "the text is worth about n interactions".

### 4.4 Frozen-encoder survey (GPU, short)
Encoders (check names against the ruMTEB leaderboard first, record the commit/revision of each): the current MiniLM
(reproduce), `cointegrated/rubert-tiny2`, `intfloat/multilingual-e5-base` (and `-large` if it fits), `BAAI/bge-m3`,
`ai-forever/ru-en-RoSBERTa`, `ai-forever/sbert_large_nlu_ru`. Follow each model card for prefixes (`passage:`, `search_document:` …)
and log the prefix. Fields: metadata only, reviews only, both (units pooled). Post-processing, fit on non-held-out items
only: none | mean-centre | PCA-whiten (128, 256) | remove top-3 PCs. Record hubness skew.
Output `reports/encoder_survey.md`: table with LIFT/COS HitRate@10, Recall@20, NDCG@20 (mean ± CI), seconds, peak
memory, chunk/truncation rate. **Pick the top two encoders** for phases D2 and E2.

Gate **G-C2:** report and stop. The human confirms the encoder choice and the label definitions.

---

## 5. Phase D2 — fast H1 test on frozen features (about one hour, mostly CPU/GPU-light)

Question: does text built from positive reviews predict a film's co-view neighbours better than the controls?

- **Target space:** PPMI-SVD (128 dims) of `R_train` with fold F's columns zeroed. It is stable and independent of
  iALS tuning. Optionally also the best B2 iALS item vectors.
- **Mapper:** ridge in closed form (λ by inner CV over non-held-out items) and a 2-layer MLP
  (hidden 1024, dropout 0.2, AdamW, early stopping on an inner validation set of items). Prediction `q̂_h = W·text_h`;
  score = cosine to the target vectors of candidate items.
- **Arms** (identical item sets; compare on **reviewed items only**, otherwise non-reviewed items dilute every
  difference):
  - `D` metadata (title, genres, description, keywords);
  - `D+R` metadata + positive reviews;
  - `D+R_shuf` metadata + reviews of a different film, matched on review count and length bucket (fixed mapping, drawn
    from the same side of the fold);
  - `D+filler` metadata + text of the same token length taken from the *descriptions* of unrelated films
    (document the choice);
  - `R` reviews only.
- **Evaluation:** item-level harness (4.1) for all three fold seeds, plus the natural-cold pool protocol (4.2).
- **Statistics:** mean ± std over fold seeds; paired bootstrap over held-out items (10,000 resamples) for
  `D+R − max(D, D+R_shuf, D+filler)`.
- **Decision rule for H1:** supported only if the CI of that difference excludes 0 on LIFT labels, in at least 2 of 3
  fold seeds, for at least one of the two encoders. Otherwise record "H1 not supported at this stage" and still
  continue to phase E2 with arm `D` as the default input (training is a stated objective of the assignment).
- **H2/H3 previews** if time allows: positive-only vs all-sentiment is impossible here (all reviews are POSITIVE; say
  so in the report); genre-only baseline against `D`.

Gate **G-H1:** write `reports/h1_quick.md` and stop for the human's decision on E2 inputs.

---

## 6. Phase E2 — train the encoder (the GPU-hours phase)

Nothing in the repo has been trained yet. This phase is where the 5070 earns its place. Run training from marimo cells that call `src/` functions, with
checkpoints (rule 7).

### 6.1 Pair construction (`src/pairs.py`)
- **Sources:** (a) Kion co-views from **train only**; (b) Kinopoisk author pairs (`author_pairs.parquet`, hashed
  authors, already capped at 50 per author/film); (c) two texts of the same film (metadata vs a review).
- **Co-view sampling:** per user, take positive views within a ±5-position window in time order, sample ≤ 20 pairs per
  user, weight `1/sqrt(n_pairs_user)`, subsample frequent items (keep probability ∝ `sqrt(t/f)`), cap 200 pairs per item
  per epoch.
- **Exclusions (leakage):** drop every pair that contains a held-out fold item, **or any natural-cold item of val or
  test** (author pairs can contain films that have zero Kion views, so this is a real leak path). Test:
  `test_pairs_exclude_heldout_and_cold`.
- Log the number of pairs per source, items covered, and the share of pairs with reviewed items.

### 6.2 Encoder and loss (`src/encoder.py`, training cell `tools/plan_cells/train_encoder.py`)
- Rung 1, **projector on cached embeddings:** 2-layer MLP (to 256 dims), InfoNCE, minutes per run, used for the whole
  arm grid and for 3 seeds.
- Rung 2, **full fine-tuning** of the best small encoder from the survey (default `rubert-tiny2`):
  mean pooling, linear head to 256, L2 norm; `max_len 256` (long units are chunked, never truncated); bf16 autocast;
  AdamW, lr 3e-5 encoder / 1e-3 head, weight decay 0.01, 6% warmup, cosine decay; batch 256 (reduce on OOM);
  temperature 0.05 (also try 0.03 and 0.1 in rung 1); symmetric InfoNCE.
- **Query and key:** one random text unit of film A (metadata or review) and one random text unit of film B. At
  inference, a film's vector is the mean over its units.
- **False negatives:** mask in-batch items equal to the anchor or its pair, items in the same canonical group, and any
  pair present in the positive set.
- **Hard negatives (add after the in-batch run works):** 1–3 per anchor from the same genre and popularity decile that
  are not co-viewed with the anchor. Report with and without.
- **Rung 3, only if rung 2 beats rung 1 by more than the CI:** `ruBERT-base` full fine-tuning (gradient checkpointing,
  batch 64–128) or LoRA (r=16, all linear layers) on `bge-m3`. Estimate first; do not start without the 100-step smoke.

### 6.3 Evaluation during training
Every 500 steps: item-level harness on the fixed fold (LIFT HitRate@10, Recall@20), mean pairwise cosine of 2,000
random items, per-dimension std. Early stopping on LIFT Recall@20, patience 4 evaluations. Save the best and the last
checkpoint plus optimizer, RNG and sampler state every 10 minutes; resuming from a checkpoint must reproduce the loss curve.

### 6.4 Arms and seeds (time-boxed)
1. Pilot (seed 0): `D` and `D+R`. If `D+R` is not above `D` by the end of the pilot, still finish the grid on rung 1
   (cheap) and report the negative result.
2. Controls `D+R_shuf`, `D+filler` on rung 1 (3 seeds each) and, if the pilot is promising, on rung 2 (2–3 seeds).
3. Report mean ± std over seeds and paired bootstrap CIs over held-out items.

### 6.5 What to compare the trained encoder with
Frozen version of the same encoder; TF-IDF; genre; popularity prior; best CF-with-n-views point (4.3). Also run it
through the natural-cold pool protocol and through section 8 as a feature.

Gate **G-E2:** `reports/encoder_training.md` with curves, cost table, arms, and a "failures and negative results" section.

---

## 7. Indicative GPU budget for a 2–4 hour session (estimates — replace with measured values)

| Step | Purpose | Rough cost | Notes |
|---|---|---|---|
| Smoke runs | time and memory per model | 10–20 min | writes the cost table |
| Frozen survey (4.4) | 5–6 encoders × fields | 30–60 min | batching fix (A2.5) matters most |
| Phase D2 | ridge/MLP, 3 fold seeds | 20–40 min | mostly small matrices |
| Rung 1 projector grid | arms × 3 seeds | 20–40 min | cached embeddings |
| Rung 2 fine-tune | `rubert-tiny2`, one main run per arm pair | 60–120 min | checkpoint every 10 min |
| Rung 3 | only if gated | measure first | may need Kaggle (2×T4) |
| Reranker (section 8) | CatBoost on GPU | 20–40 min | after E2 |

If time is short, skip in this order: Rung 3, the extra seeds of Rung 2, hard negatives; never skip the controls.

---

## 8. Phase F2 — rolling-origin hybrid / reranker

- **Folds (same 7-day horizon each):** origin T−14d (labels in [T−14d, T−7d)) for reranker training; origin T−7d
  (the current val) for model selection; origin T (test) at G-TEST. Base models are refit at each origin.
- **Candidates per user:** ItemKNN top-100, EASE top-100, iALS top-50, Popular-decay top-50, text-KNN top-50 (the only
  source that can surface cold films).
- **Features:** per-source rank and normalised score; item age (B2.4); item popularity over 1, 7, 30 days; user history
  length, mean `watched_pct`, recency of the last view; cosine to the last item, to the recency-weighted profile and
  max over history (encoder vectors); genre overlap; `is_cold`.
- **Model:** CatBoost on GPU, `YetiRank` or `Logloss` grouped by user, early stopping on the validation origin.
- **Reports:** against each single source, plus feature-group ablations (no text, no item age), with slices and CIs.
- **Acceptance:** reranker ≥ best single source on val with a CI that excludes a loss; if it does not beat
  Popular-decay + CF blend (B2.3), say so.

Gate **G-F2:** report and stop.

---

## 9. G-TEST — the single test evaluation

Only after the human approves. Freeze at most 8 configurations in `configs/final/*.yaml`: Popular-decay, best
ItemKNN, best EASE, best iALS, the B2.3 blend, best text model (item-level and user-level), the reranker.
Refit on train + val (B2.6), evaluate each once on test with per-user output, log to `runs/test_evals.jsonl`. Report
the natural-cold test slice (226 items, pool and mixed) and the item-level harness fixed fold. Do not change anything
after seeing test numbers; if a defect is found, document it and ask the human.

---

## 10. Phase G2 — aesthetic space (after E2 only)

Use the best encoder's film vectors. Residual k-means with soft membership and a continuous K-dimensional projection;
sweep K ∈ {8, 16, 32, 64, 128, 256, 512} but cap the upper end by the number of films with ≥2 informative texts
(reviewed items are 7,651 only); stability by ARI/NMI across seeds; genre control (AUC of predicting co-viewed
pairs from cluster profiles versus genre profiles); labels from top terms and typical films; LLM labels only as
suggestions for human review. Keep "latent aesthetic factors" wording and make no novelty claims.

---

## 11. Red flags and troubleshooting

| Observation | Check |
|---|---|
| Any non-oracle user-level Recall@10 above ~0.30 | leakage: splits, reviews after boundary (N3), cold exclusion |
| Large val/test gap (more than 20% relative) | window definition, `val_start` used consistently, refit protocol |
| Arms give identical metrics | assert the arm text hashes differ; check cache key (D10) |
| Content model: high Coverage, high Novelty, low Recall | hubness/anisotropy; print popularity decile shares |
| Training loss drops, item-level metric flat | title/actor names leaking through masks; false negatives; temperature |
| Embeddings collapse (mean pairwise cosine → 1) | lower lr, larger batch, mask false negatives, check bf16 overflow |
| NaN loss in bf16 | gradient clipping 1.0, check inputs for empty strings |
| OOM | shorter `max_len`, smaller batch, gradient checkpointing, chunk the Gram matrices |
| Model not found offline | download first (`local_files_only=True` is on) |
| `faiss` missing on Python 3.15 | use torch matmul on GPU; 16k × 16k similarity is trivial |
| marimo kernel dies / stale `src/` | restart the notebook server, resume from the last checkpoint |
| Grid winner at the edge | extend the grid (N2) before reporting |

---

## 12. What to report at every STOP-GATE

1. What was run (run IDs, config paths, commit hash), what was skipped and why.
2. A table of the key numbers with CIs and slices; negative results first if there are any.
3. Retractions or corrections of earlier statements.
4. Cost table additions (time, peak memory).
5. Open questions for the human, each with a proposed default.
6. Updated `STATUS.md` and `CHANGELOG.md` committed.
