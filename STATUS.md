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

## Results on val (K=10) — see `runs/val/*/metrics.json`
- Popular all-time: Recall 0.1708. Time-decayed (tau=1): **0.2049** (D6 confirmed:
  recency matters). last-7d: 0.2026.
- iALS (fixed b, f64/a10/r0.1/i12): Recall 0.0945 (single run; grid pending rerun).
- ItemKNN grid run was **invalid** (passed `R_train` instead of val-viewed rows);
  cell source fixed, rerun pending. EASE/text/cold pending.

## Blockers / notes
- Marimo kernel does not reload `src/` after import — restart the notebook
  server after framework edits. A fresh kernel once failed to import torch
  (DLL load) while other processes held the GPU.
- Headless `marimo edit` has no session until a WS client connects;
  `tools/hold_session.py` holds one open. Port 2720 was closed by request;
  2718 (user's server) is untouched.
- `faiss-cpu` unavailable on Python 3.15 — retrieval stays sklearn/numpy.
- All 120,616 reviews in `texts_sample` are POSITIVE (sentiment filter is a no-op).

## STOP-GATE
No test evaluation since the baseline. Test runs require human approval.
