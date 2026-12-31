interactions = data.load_interactions()
items = data.load_items()
texts = data.load_texts()
splits = data.build_splits(interactions, val_days=7, test_days=7)
train_df, val_df, test_df = splits["train"], splits["val"], splits["test"]
print(f"train {splits['val_start']}  val [{splits['val_start']}, {splits['test_start']})  "
      f"test >= {splits['test_start']}")
print(f"positive views: train={len(train_df)} val={len(val_df)} test={len(test_df)}")
assert splits["val"]["last_watch_dt"].max() < splits["test_start"], "val/test overlap!"

user_ids_all = np.sort(interactions["user_id"].unique())
item_ids_all = np.sort(items["item_id"].unique())
R_train, W_train = data.build_matrices(train_df, user_ids_all, item_ids_all)
# Confidence sources for iALS (N1): pct matrix (.data = watched_pct) and
# logdur matrix (.data = total_dur) — fitting pct on binary R_train is a no-op.
PCT_train = data.build_value_matrix(train_df, user_ids_all, item_ids_all, "pct")
LOGDUR_train = data.build_value_matrix(train_df, user_ids_all, item_ids_all, "logdur")
print(f"review train boundary: {data.REVIEW_TRAIN_END}; texts split={texts['split'].value_counts().to_dict()}")
pop_train = data.popularity_by_item(train_df, item_ids_all)
canon_map = data.canonical_map(texts)
cold_val_items = data.cold_items(val_df, train_df, canon_map)
cold_test_items = data.cold_items(test_df, train_df, canon_map)
print(f"users={len(user_ids_all)} items={len(item_ids_all)} "
      f"mapped_canonical={len(canon_map)} cold_val={len(cold_val_items)} "
      f"cold_test={len(cold_test_items)}")


def eval_users_viewed(eval_df):
    """Warm users of eval split + their train-viewed csr (aligned rows)."""
    warm_users = np.sort(eval_df.loc[eval_df["user_id"].isin(
        set(train_df["user_id"])), "user_id"].unique())
    pos = np.searchsorted(user_ids_all, warm_users)
    return warm_users, R_train[pos], W_train[pos]


def log_eval(tag, config, reco, gt_df, extra=None):
    """Metrics + hubness + decile shares -> runs/<tag>/ ; returns metric dict.

    Persists per_user.parquet (N6) so paired bootstrap CIs can be computed.
    """
    _m, _pu = metrics.evaluate_recos(
        reco, gt_df, K=K, catalog_size=len(item_ids_all),
        popularity={int(i): int(c) for i, c in zip(item_ids_all, pop_train)},
        return_per_user=True)
    _m["hubness_skew"] = metrics.hubness_skew(reco, K=K)
    _m.update(metrics.popularity_decile_shares(reco, pop_train, item_ids_all, K=K))
    _log = RunLog(f"val/{tag}", config, seed=SEED)
    _log.finish(_m, extra=extra, per_user=_pu)
    print(f"{tag:42s} Recall@10={_m['Recall@K']:.4f} MAP@10={_m['MAP@K']:.4f} "
          f"NDCG@10={_m['NDCG@K']:.4f} Cov={_m['Coverage@K']:.3f} Nov={_m['Novelty@K']:.3f}")
    return _m


val_users, val_viewed, val_W = eval_users_viewed(val_df)
