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
