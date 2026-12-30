MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
units_none = textmod.build_units(items, texts, informativeness="none", max_reviews=5)
units_strict = textmod.build_units(items, texts, informativeness="strict", max_reviews=5)
print(f"units none: {sum(len(v) for v in units_none.values())} "
      f"(items with reviews: {sum(1 for v in units_none.values() if len(v) > 1)})")
print(f"units strict: {sum(len(v) for v in units_strict.values())}")
print(f"sentiment in texts_sample: {texts['sentiment'].value_counts().to_dict()}")

emb_none, rep_none = textmod.encode_units(units_none, item_ids_all, MODEL_NAME,
                                          DERIVED / "emb_units", device=DEVICE, max_len=128)
emb_strict, rep_strict = textmod.encode_units(units_strict, item_ids_all, MODEL_NAME,
                                              DERIVED / "emb_units", device=DEVICE, max_len=128)
print("none:", {k: rep_none[k] for k in ("from_cache", "chunk_rate", "n_units", "n_chunks")})
print("strict:", {k: rep_strict[k] for k in ("from_cache", "chunk_rate", "n_units", "n_chunks")})

text_results = {}
for _emb_name, _emb in [("none", emb_none), ("strict", emb_strict)]:
    for _mode in ["mean", "max", "sum"]:
        for _center in [False, True]:
            _name = f"text_{_emb_name}_{_mode}_center{int(_center)}"
            _model = models.TransformerContent(mode=_mode, center=_center).fit(
                _emb, R_train, pop_train)
            _reco = _model.recommend(val_users, val_viewed, item_ids_all, val_W, k=K)
            text_results[_name] = log_eval(
                _name, {"model": "transformer", "units": _emb_name, "mode": _mode,
                        "center": _center, "max_len": 128}, _reco, val_df)
            del _model
            gc.collect()
            torch.cuda.empty_cache()
text_results = pd.DataFrame(text_results).T
text_results
