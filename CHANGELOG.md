# Changelog

## Unreleased
- Added `plan_part1.py` notebook + `src/` framework (data, metrics, models,
  text units, run logging) per `plan_part1.md`.
- Fixed iALS: RHS confidence `c = 1 + alpha*f` (was `alpha*f` in the notebook
  and `1` in the first `src` draft); confidence now lives in `R.data`.
  Adaptive edge-chunk in `_als_update` (avoid `(100k, f, f)` OOM at f>=128).
- Added validation window (7 days before the 7-day test) and cold-film
  protocol grouped by `canonical_kp_id` (D1, D8, D11).
- Popular: time-decayed and last-N-days variants (D6).
- ItemKNN: vectorized top-k pruning; EASE^R; unit-based text encoding with
  hashed cache key (D2, D9, D10).
- Tests: `tests/test_leakage.py` (5/5).
- Committed `plan_part1.md` (playbook).
