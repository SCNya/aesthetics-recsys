# Status

## Where we are
- Baseline notebook `nlp_recsys.py` (Popular / ItemKNN / iALS / TF-IDF / transformer / hybrid)
  is done; test table is in `.pi/PROGRESS.md`. Do not re-tune on test.
- `plan_part1.py` notebook (new, framework in `src/`) implements the
  `plan_part1.md` playbook: validation window, cold protocols, fixed models.
  Cells are created/run via `tools/build_plan_cells.py` + `tools/run_plan_queue.py`.
- Framework: `src/data.py`, `src/metrics.py`, `src/models.py`, `src/text.py`,
  `src/runlog.py`. Tests: `tests/test_leakage.py` (5/5 green).

## Protocols (fixed)
- train < 2021-08-08; val [2021-08-08, 2021-08-15); test >= 2021-08-15
  (test identical to the published baseline; `split_config.json`'s val window
  overlaps the baseline test, so it is not used for tuning).
- Positive view = `total_dur >= 300`. Cold = >=1 positive val view, zero
  positive train views, grouped by `canonical_kp_id` where mapped (7,651 items;
  no twins in the mapping; `items.parquet` has no canonical column).

## Results on val (K=10) — see `runs/val/*/metrics.json` (plan_part2 A2 done)
- Popular decay tau=1: **0.2049** (last-1d 0.2047, tau=3 0.2037).
- ItemKNN n1000/asym 0.4/shrink 10: **0.2002** (asym 0.4 > 0.5 > 0.6).
- EASE^R lam=200k: **0.1969** (lam 100k-1M all 0.194-0.197, flat).
- iALS: best binary f256/a40/r100/i20/reg_scaled **0.1755**; pct/logdur
  confidence worse than binary (pct f64 a20 0.108). Full 24-trial grid
  not completed (t0-t5 + 5 targeted only) — enough: iALS < KNN/EASE/Popular.
- Content: BM25 meta **0.0649** > TF-IDF meta 0.0630; adding reviews
  HURTS (TF-IDF+rev 0.027, BM25+rev 0.034). Genre profile 0.0058.
- Pending: a2_cold pool, B2 time-aware, C2 item-level, D2 H1. Then STOP
  before E2 encoder training (human runs it).

## Blockers / notes
- Marimo kernel does not reload `src/` after import — restart the notebook
  server after framework edits (or `importlib.reload`). A fresh kernel once
  failed to import torch (DLL load) while other processes held the GPU.
- `run_existing_cells._run` has NO timeout (was 1800s, killed a progressing
  iALS grid). Monitor via `runs/val/` mtimes + `nvidia-smi`, never kill a
  progressing cell; two queues against one kernel corrupt each other.
- Headless `marimo edit` has no session until a WS client connects;
  `tools/hold_session.py` holds one open. Port 2720 was closed by request;
  2718 (user's server) is untouched.
- `faiss-cpu` unavailable on Python 3.15 — retrieval stays sklearn/numpy.
- All 120,616 reviews in `texts_sample` are POSITIVE (sentiment filter is a no-op).

## STOP-GATE
No test evaluation since the baseline. Test runs require human approval.
