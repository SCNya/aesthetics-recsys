import gc as _gc
_gc.collect(); torch.cuda.empty_cache()
# E2.1 Pair construction (train only). Forbidden = natural-cold val/test items
# (held-out fold items are filtered per fold at training time, not here).
# DO NOT TRAIN YET: this cell only builds and reports the pair set.
from src import pairs as pairmod
_a, _b, _w = pairmod.coview_pairs(train_df, max_pairs_per_user=20, window=5, seed=SEED)
print(f"co-view pairs (raw): {len(_a)}")
_a, _b = pairmod.filter_pairs(_a, _b, forbidden_items=set(cold_val_items) | set(cold_test_items))
print(f"co-view pairs (after cold exclusion): {len(_a)}")
_author = pairmod.author_pairs()
print(f"author pairs (raw): {len(_author)}")
_author = _author[~np.isin(_author[:, 0], list(set(cold_val_items) | set(cold_test_items))) &
                  ~np.isin(_author[:, 1], list(set(cold_val_items) | set(cold_test_items)))]
print(f"author pairs (after cold exclusion): {len(_author)}")
pair_stats = {"n_coview": int(len(_a)), "n_author": int(len(_author)),
              "coview_items_covered": int(len(set(_a.tolist()) | set(_b.tolist())))}
print(pair_stats)
