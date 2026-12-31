# E2.2 Rung 1 projector training on cached MiniLM embeddings.
# >>> PREPARED, NOT RUN: the human launches this cell themselves. <<<
# Estimate first: 100-step smoke, extrapolate, then full run with checkpoints.
from src import encoder as encmod
from src import pairs as _pairmod2
# Encode units once (cached by hash) for the D+R arm.
_units_tr = textmod.build_units(items, texts, informativeness="none", max_reviews=8, seed=SEED)
_emb_tr, _rep_tr = textmod.encode_units(_units_tr, item_ids_all, MODEL_NAME,
                                        DERIVED / "emb_units", device=DEVICE, max_len=128)
print("encode:", _rep_tr)
# Co-view pairs as positions into item_ids_all, cold items excluded.
_a_ids, _b_ids, _w = _pairmod2.coview_pairs(train_df, max_pairs_per_user=20, window=5, seed=SEED)
_a_ids, _b_ids = _pairmod2.filter_pairs(_a_ids, _b_ids, forbidden_items=set(cold_val_items) | set(cold_test_items))
_pos = {int(v): i for i, v in enumerate(item_ids_all)}
_a_pos = np.array([_pos[int(x)] for x in _a_ids if int(x) in _pos], dtype=np.int64)
_b_pos = np.array([_pos[int(x)] for x in _b_ids if int(x) in _pos], dtype=np.int64)
# Smoke: 100 steps first.
_model_smoke, _hist_smoke = encmod.train_projector(
    _emb_tr, _a_pos[:512], _b_pos[:512], epochs=1, batch=256, seed=SEED, device=DEVICE)
print(f"smoke 100-step loss: first={_hist_smoke[0]:.4f} last={_hist_smoke[-1]:.4f}")
# Full run (uncomment / run by the human after the smoke estimate):
# _model, _hist = encmod.train_projector(_emb_tr, _a_pos, _b_pos, epochs=20,
#                                         batch=256, seed=SEED, device=DEVICE)
# torch.save({"state": _model.state_dict(), "history": _hist},
#            DERIVED / "projector_rung1_seed42.pt")
print("READY: uncomment the full-run block to train (human action).")
