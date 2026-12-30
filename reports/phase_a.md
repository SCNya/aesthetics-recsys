# Phase A — validation window, cold protocol, Popular/iALS/ItemKNN/EASE

Status: **draft / partial**. Val-only runs; test untouched (STOP-GATE).

## Protocol
train < 2021-08-08 (3,531,734 positive views), val [2021-08-08, 2021-08-15)
(300,977 views, 87,906 warm users), test >= 2021-08-15 (unchanged from baseline).
Cold items in val: 154; in test: 226 (grouped by `canonical_kp_id` where mapped).

## Findings so far
- **D6 confirmed:** time-decayed Popularity (tau=1d) Recall@10 0.2049 vs
  all-time 0.1708 on val. Recency dominates in this window.
- **Val is harder for ItemKNN** than test (0.075 invalid run — see below;
  a clean test run with the same code path gives 0.161). Likely recency /
  catalog churn; to be confirmed by the corrected rerun.
- **iALS fix verified:** closed-form brute-force test passes
  (`tests/test_leakage.py::test_ials_matches_brute_force`).
  First fixed-b run (f64/a10/r0.1/i12): Recall@10 0.0945 on val.
- **Bug caught by review:** first ItemKNN/EASE cells passed full `R_train`
  instead of val-aligned viewed rows — scores were for the wrong users.
  Fixed in cell sources; rerun pending.
- **D9:** all 120,616 reviews are POSITIVE — sentiment filtering is a no-op;
  remaining corpus defects are freshest-5-any and 500-char truncation,
  addressed by unit encoding in `src/text.py` (pending run).
- **D11:** no twins among the 7,651 mapped items; `items.parquet` has no
  canonical column, so twin grouping covers reviewed items only.

## Pending (after server restart on a clean port)
exp_itemknn (corrected), exp_ease, exp_ials (full grid), exp_text, exp_cold,
summary. Then STOP-GATE: human approval before any test run.
