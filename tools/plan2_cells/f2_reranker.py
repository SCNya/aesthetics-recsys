# F2 rolling-origin reranker (PREPARED, NOT RUN: needs `uv add catboost`
# and the E2 encoder). Features per candidate: per-source rank/score, item age,
# popularity 1/7/30d, user history stats, encoder cosines, genre overlap, is_cold.
# Origins: T-14d (train), T-7d (selection), T (test, G-TEST only).
raise RuntimeError("F2 prepared only: install catboost and run after E2 gate.")
