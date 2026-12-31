# Summary of all val runs in runs/val/* (excluding cold_pool/per-user artefacts).
import glob
_rows = []
for _f in sorted(glob.glob("runs/val/*/metrics.json")):
    try:
        _m = json.load(open(_f, encoding="utf-8"))
    except Exception:
        continue
    if "Recall@K" in _m:
        _rows.append({"run": _f.removeprefix("runs/val/").removesuffix("/metrics.json"),
                      "model": _m.get("model", "?"), "Recall@K": _m["Recall@K"],
                      "MAP@K": _m.get("MAP@K"), "NDCG@K": _m.get("NDCG@K"),
                      "Coverage@K": _m.get("Coverage@K"), "Novelty@K": _m.get("Novelty@K"),
                      "hubness_skew": _m.get("hubness_skew")})
summary2_table = pd.DataFrame(_rows).sort_values("Recall@K", ascending=False)
summary2_table
