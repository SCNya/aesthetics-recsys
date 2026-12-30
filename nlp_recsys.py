import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")

with app.setup(hide_code=True):

    import gc
    import json
    import re
    import time
    from pathlib import Path

    import numpy as np
    import pandas as pd
    import torch
    from scipy import sparse
    from sklearn.feature_extraction.text import TfidfVectorizer

    ROOT = Path.cwd()
    DATA = ROOT / "dataset"
    DERIVED = DATA / "derived"
    DERIVED.mkdir(parents=True, exist_ok=True)

    SEED = 42
    K = 10
    MIN_DUR = 300          # секунд, порог положительного просмотра (семинар 2)
    TEST_DAYS = 7          # последние 7 дней Kion — тест
    CHUNK = 2000           # пользователей за один проход при скоринге
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # Трансформер для контентных эмбеддингов. Альтернатива из задания:
    # "DeepPavlov/rubert-tiny2" (только русский) — поменять здесь и очистить кэш.
    MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    EMB_CACHE = DERIVED / ("item_embeddings__" + re.sub(r"[^A-Za-z0-9_.-]", "_", MODEL_NAME) + ".npy")
    EMB_IDS_CACHE = DERIVED / ("item_ids__" + re.sub(r"[^A-Za-z0-9_.-]", "_", MODEL_NAME) + ".npy")

    IALS_FACTORS = 32
    IALS_ALPHA = 10.0
    IALS_REG = 0.1
    IALS_ITERS = 8
    ITEMKNN_NEIGHBORS = 100
    HYBRID_W_IALS = 0.5

    print("root:", ROOT)
    print("device:", DEVICE, "| torch", torch.__version__, "| cuda", torch.version.cuda)
    print("model:", MODEL_NAME)
    print("split_config:", json.loads((DATA / "split_config.json").read_text(encoding="utf-8")))


@app.cell(hide_code=True)
def intro():

    import marimo as mo

    mo.md(r"""
    # NLP recsys на Kion: трансформер + ID-модели

    Пайплайн, построенный на семинаре 2 (Popular / ItemKNN / iALS, метрики по топ-10)
    и на собранном датасете (`dataset/`): Kion-взаимодействия + отзывы Кинопоиска
    и рецензии критиков, уже сопоставленные с `item_id`.

    **Сплит.** Взаимодействия: последние 7 дней (`> split_date`) — тест, только тёплые
    пользователи; просмотры `< 300` секунд не считаются сигналом (как в семинаре).
    Отзывы: только `split == train` из `dataset/split_config.json` (дата `< 2021-08-06`),
    то есть строго раньше тестового окна взаимодействий (`2021-08-15..22`). Тексты
    отзывов и пары авторов используются **только** для обучения эмбеддингов/профилей,
    в тест они не попадают.

    **Модели.** Popular, ItemKNN, iALS (Hu et al., 2008; batched ALS на GPU),
    TF-IDF-контентная модель, трансформер-контентная модель (эмбеддинги
    `название + жанры + описание + ключевые слова + агрегат train-отзывов`),
    гибрид iALS + трансформер (rank-fusion).

    **Метрики.** Recall@10, MAP@10, NDCG@10, Coverage@10, Novelty@10 — как в семинаре.
    """)
    return (mo,)


@app.cell(hide_code=True)
def load_data():

    interactions = pd.read_parquet(DATA / "kion" / "interactions.parquet")
    items = pd.read_parquet(DATA / "kion" / "items.parquet")
    users = pd.read_parquet(DATA / "kion" / "users.parquet")
    texts = pd.read_parquet(DATA / "kinopoisk" / "texts_sample.parquet")

    print("interactions:", interactions.shape, interactions.dtypes.to_dict())
    print("items:", items.shape, "| users:", users.shape, "cols:", list(users.columns))
    print("texts_sample:", texts.shape, "| splits:", texts["split"].value_counts().to_dict())

    # Только train-отзывы: в texts_sample они все train по построению коллектора.
    train_texts = texts[texts["split"] == "train"].copy()
    assert (texts["split"] == "train").all(), "texts_sample должен содержать только train"

    def _clean(s):
        return s.fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()

    # Текст фильма из метаданных Kion.
    item_text = (
        _clean(items["title"]) + ". " + _clean(items["genres"]) + ". "
        + _clean(items["description"]) + " " + _clean(items["keywords"])
    )
    items = items.assign(item_text=item_text.values)

    # Агрегат train-отзывов на фильм: до 5 самых свежих, замаскированные названия.
    text_col = "text_masked" if "text_masked" in train_texts.columns else "text"
    train_texts["_date"] = pd.to_datetime(train_texts["date"], errors="coerce")
    _top5 = (
        train_texts.sort_values("_date", ascending=False)
        .groupby("kion_item_id", group_keys=False)
        .head(5)
    )
    review_text_by_item = _top5.groupby("kion_item_id")[text_col].apply(
        lambda s: " ".join(x[:500] for x in s.fillna("").astype(str))
    ).to_dict()
    n_reviews_by_item = train_texts.groupby("kion_item_id").size().to_dict()

    print("items with description:", int((items["description"].fillna("").str.len() > 0).sum()), "/", len(items))
    print("items with train reviews:", len(review_text_by_item), "| reviews per item (median):",
          float(np.median(list(n_reviews_by_item.values()))) if n_reviews_by_item else 0)
    items.head(3)[["item_id", "title", "genres", "item_text"]]
    return interactions, items, review_text_by_item


@app.cell(hide_code=True)
def split(interactions, items):

    views = interactions[interactions["total_dur"] >= MIN_DUR].copy()
    split_date = views["last_watch_dt"].max() - pd.Timedelta(days=TEST_DAYS)
    train_views = views[views["last_watch_dt"] <= split_date].copy()
    test_views = views[views["last_watch_dt"] > split_date].copy()
    test_views = test_views[test_views["user_id"].isin(train_views["user_id"].unique())].copy()
    test_users = np.sort(test_views["user_id"].unique())

    # Индексы пользователей/фильмов в порядке train (тёплые пользователи и все фильмы).
    user_ids_all = np.sort(train_views["user_id"].unique())
    item_ids_all = items["item_id"].to_numpy()
    user_to_idx = {u: i for i, u in enumerate(user_ids_all)}
    item_to_idx = {i: j for j, i in enumerate(item_ids_all)}
    train_user_idx = train_views["user_id"].map(user_to_idx).to_numpy()
    train_item_idx = train_views["item_id"].map(item_to_idx).to_numpy()
    test_user_idx = test_views["user_id"].map(user_to_idx).to_numpy()
    test_item_idx = test_views["item_id"].map(item_to_idx).to_numpy()

    # Бинарная матрица просмотров (train) и матрица весов watched_pct/100.
    R_train = sparse.csr_matrix(
        (np.ones(len(train_views), dtype=np.float32), (train_user_idx, train_item_idx)),
        shape=(len(user_ids_all), len(item_ids_all)),
    )
    W_train = sparse.csr_matrix(
        (np.clip(train_views["watched_pct"].fillna(0).to_numpy() / 100.0, 0.0, 1.0).astype(np.float32),
         (train_user_idx, train_item_idx)),
        shape=R_train.shape,
    )
    R_test_users = R_train[np.searchsorted(user_ids_all, test_users)]  # строки test-пользователей
    W_test_users = W_train[np.searchsorted(user_ids_all, test_users)]
    item_popularity = np.asarray(R_train.sum(axis=0)).ravel().astype(np.int64)

    print(f"views >= {MIN_DUR}s: {len(views):,} | split_date: {split_date:%Y-%m-%d}")
    print(f"train: {len(train_views):,} views, {len(user_ids_all):,} users, {len(item_ids_all):,} items")
    print(f"test:  {len(test_views):,} views, {len(test_users):,} warm users")
    print(f"R_train nnz: {R_train.nnz:,} | density: {R_train.nnz / (R_train.shape[0] * R_train.shape[1]):.4%}")
    print("views per user (train) median:", float(np.median(np.diff(R_train.indptr))))
    return (
        R_test_users,
        R_train,
        W_test_users,
        item_ids_all,
        item_popularity,
        test_users,
        test_views,
        train_views,
        user_ids_all,
    )


@app.cell(hide_code=True)
def metrics(item_ids_all, item_popularity):

    def evaluate_recos(reco, test_df, K=10, catalog_size=None, popularity=None):
        """Recall@K, MAP@K, NDCG@K, Coverage@K, Novelty@K (векторно, без циклов по юзерам)."""
        reco = reco[reco["rank"] <= K]
        gt_sizes = test_df.groupby("user_id")["item_id"].size().rename("gt_n")
        merged = reco.merge(
            test_df[["user_id", "item_id"]].drop_duplicates().assign(hit=1),
            on=["user_id", "item_id"], how="left",
        ).fillna({"hit": 0})
        merged = merged.sort_values(["user_id", "rank"])
        g = merged.groupby("user_id", sort=False)
        cum_hits = g["hit"].cumsum()
        ap_num = (cum_hits / merged["rank"] * merged["hit"]).groupby(merged["user_id"]).sum()
        dcg = (merged["hit"] / np.log2(merged["rank"] + 1)).groupby(merged["user_id"]).sum()
        per_user = g.size().rename("n_reco").to_frame().join(gt_sizes).join(ap_num.rename("ap_num")).join(dcg.rename("dcg"))
        hits_sum = g["hit"].sum().rename("hits_sum")
        per_user = per_user.join(hits_sum)
        per_user["Recall@K"] = per_user["hits_sum"] / per_user["gt_n"]
        per_user["MAP@K"] = per_user["ap_num"] / per_user["gt_n"]
        # compute IDCG via lookup on distinct gt_n values
        idcg_lookup = {m: float(np.sum(1.0 / np.log2(np.arange(2, min(K, m) + 2)))) for m in per_user["gt_n"].unique()}
        per_user["NDCG@K"] = per_user["dcg"] / per_user["gt_n"].map(idcg_lookup).replace(0, np.nan)
        per_user = per_user.dropna(subset=["gt_n"])
        coverage = reco["item_id"].nunique() / catalog_size if catalog_size else np.nan
        if popularity is not None:
            inv_freq = reco["item_id"].map(lambda i: 1.0 / np.log2(2.0 + popularity.get(int(i), 0)))
            novelty = float(inv_freq.mean())
        else:
            novelty = np.nan
        return {
            "Recall@K": float(per_user["Recall@K"].mean()),
            "MAP@K": float(per_user["MAP@K"].mean()),
            "NDCG@K": float(per_user["NDCG@K"].mean()),
            "Coverage@K": float(coverage),
            "Novelty@K": novelty,
            "n_users": len(per_user),
        }

    def score_chunks_to_reco(score_matrix, user_ids_chunk, viewed_csr, k=K):
        """score_matrix: (n_users, n_items) dense; viewed_csr: строки тех же пользователей."""
        scores = np.asarray(score_matrix, dtype=np.float32).copy()
        scores[viewed_csr.toarray() > 0] = -np.inf
        n_take = min(k, scores.shape[1])
        part = np.argpartition(-scores, n_take - 1, axis=1)[:, :n_take]
        # Сортировка внутри чанка по убыванию счёта.
        cand_scores = scores[np.arange(scores.shape[0])[:, None], part]
        local_order = np.argsort(-cand_scores, axis=1)
        item_pos = np.take_along_axis(part, local_order, axis=1)
        frame = pd.DataFrame({
            "user_id": np.repeat(user_ids_chunk, n_take),
            "item_id": item_ids_all[item_pos.ravel()],
            "score": cand_scores[np.arange(scores.shape[0])[:, None], local_order].ravel(),
            "rank": np.tile(np.arange(1, n_take + 1), scores.shape[0]),
        })
        return frame[frame["score"] > -np.inf].reset_index(drop=True)

    pop_by_item = {int(i): int(c) for i, c in zip(item_ids_all, item_popularity)}
    return evaluate_recos, pop_by_item, score_chunks_to_reco


@app.cell(hide_code=True)
def popular(item_ids_all, item_popularity, items, test_users):

    popular_items = item_ids_all[np.argsort(-item_popularity)[:K]]
    reco_popular = pd.DataFrame({
        "user_id": np.repeat(test_users, K),
        "item_id": np.tile(popular_items, len(test_users)),
        "rank": np.tile(np.arange(1, K + 1), len(test_users)),
    }).assign(score=1.0)
    print("Popular top-10:", items.set_index("item_id").loc[popular_items, "title"].tolist())
    print(reco_popular.head(K).to_string(index=False))
    return (reco_popular,)


@app.cell(hide_code=True)
def itemknn(
    R_test_users,
    R_train,
    item_popularity,
    score_chunks_to_reco,
    test_users,
):

    # Косинусное сходство фильмов по бинарной матрице просмотров, топ-100 соседей.
    _t0 = time.time()
    co_view = (R_train.T @ R_train).tocsr()
    co_view.setdiag(0)
    co_view.eliminate_zeros()
    norms = np.sqrt(item_popularity.astype(np.float64))
    # sim[i, j] = co_view[i, j] / (sqrt(pop_i) * sqrt(pop_j)).
    sim = co_view.copy()
    rows_idx = np.repeat(np.arange(sim.shape[0]), np.diff(sim.indptr))
    sim.data = (co_view.data / (norms[rows_idx] * norms[sim.indices])).astype(np.float32)
    # Топ-N соседей в каждой строке.
    lil = sim.tolil()
    for _r in range(lil.shape[0]):
        if len(lil.data[_r]) > ITEMKNN_NEIGHBORS:
            keep = np.argsort(lil.data[_r])[-ITEMKNN_NEIGHBORS:]
            keep.sort()
            lil.rows[_r] = [lil.rows[_r][j] for j in keep]
            lil.data[_r] = [lil.data[_r][j] for j in keep]
    item_sim = lil.tocsr()
    print(f"ItemKNN similarity built in {time.time() - _t0:.1f}s, nnz={item_sim.nnz:,}")

    _parts = []
    for _start in range(0, len(test_users), CHUNK):
        _end = min(_start + CHUNK, len(test_users))
        _scores = (R_test_users[_start:_end] @ item_sim.T).toarray()
        _parts.append(score_chunks_to_reco(_scores, test_users[_start:_end], R_test_users[_start:_end]))
    reco_itemknn = pd.concat(_parts, ignore_index=True)
    print("reco_itemknn:", reco_itemknn.shape)
    item_sim = None
    co_view = None
    gc.collect()
    return (reco_itemknn,)


@app.cell(hide_code=True)
def ials(
    R_test_users,
    R_train,
    score_chunks_to_reco,
    test_users,
    user_ids_all,
):

    def _als_update(R_csr, other, alpha, reg, chunk=4096, edge_chunk=100_000):
        """Один полушаг ALS: other — факторы второй стороны, R_csr — бинарная матрица."""
        n_rows, f = R_csr.shape[0], other.shape[1]
        device = other.device
        out = torch.zeros(n_rows, f, device=device, dtype=torch.float32)
        base = other.T @ other + reg * torch.eye(f, device=device, dtype=torch.float32)
        indptr, indices = R_csr.indptr, R_csr.indices
        for start in range(0, n_rows, chunk):
            end = min(start + chunk, n_rows)
            n_c = end - start
            A = base.repeat(n_c, 1, 1)
            b = torch.zeros(n_c, f, device=device, dtype=torch.float32)
            ptr = indptr[start:end + 1]
            owners = np.repeat(np.arange(n_c), np.diff(ptr))
            idx = indices[indptr[start]:indptr[end]]
            for e0 in range(0, len(idx), edge_chunk):
                e_idx = torch.tensor(idx[e0:e0 + edge_chunk], device=device)
                owners_t = torch.tensor(owners[e0:e0 + edge_chunk], device=device)
                q = other[e_idx]
                A.index_add_(0, owners_t, alpha * (q.unsqueeze(1) * q.unsqueeze(2)))
                b.index_add_(0, owners_t, alpha * q)
            out[start:end] = torch.linalg.solve(A, b.unsqueeze(-1)).squeeze(-1)
        return out

    def fit_ials(R_csr, factors=IALS_FACTORS, alpha=IALS_ALPHA, reg=IALS_REG,
                 iterations=IALS_ITERS, seed=SEED, device=DEVICE):
        R_bin = R_csr.copy(); R_bin.data = np.ones_like(R_bin.data, dtype=np.float32)
        R_bin_T = R_bin.T.tocsr()
        torch.manual_seed(seed)
        Q = torch.randn(R_bin.shape[1], factors, device=device, dtype=torch.float32) / np.sqrt(factors)
        P = torch.zeros(R_bin.shape[0], factors, device=device, dtype=torch.float32)
        for it in range(iterations):
            _t0 = time.time()
            P = _als_update(R_bin, Q, alpha, reg)
            Q = _als_update(R_bin_T, P, alpha, reg)
            print(f"iALS iter {it + 1}/{iterations}: {time.time() - _t0:.1f}s, "
                  f"|P| mean {P.norm(dim=1).mean():.3f}, |Q| mean {Q.norm(dim=1).mean():.3f}")
        return P.detach().cpu().numpy(), Q.detach().cpu().numpy()

    P_factors, Q_factors = fit_ials(R_train)

    _parts = []
    for _start in range(0, len(test_users), CHUNK):
        _end = min(_start + CHUNK, len(test_users))
        _scores = P_factors[np.searchsorted(user_ids_all, test_users[_start:_end])] @ Q_factors.T
        _parts.append(score_chunks_to_reco(_scores, test_users[_start:_end], R_test_users[_start:_end]))
    reco_ials = pd.concat(_parts, ignore_index=True)
    print("reco_ials:", reco_ials.shape)
    return P_factors, Q_factors, reco_ials


@app.cell(hide_code=True)
def tfidf(R_test_users, W_test_users, items, score_chunks_to_reco, test_users):

    tfidf = TfidfVectorizer(max_features=20000, min_df=3, sublinear_tf=True)
    tfidf_item = tfidf.fit_transform(items["item_text"].tolist())  # (n_items, vocab), без утечки меток
    print("tfidf_item:", tfidf_item.shape, "| vocab sample:", tfidf.get_feature_names_out()[:10].tolist())

    _parts = []
    for _start in range(0, len(test_users), CHUNK):
        _end = min(_start + CHUNK, len(test_users))
        _profiles = (W_test_users[_start:_end] @ tfidf_item).toarray()  # пользователи x vocab
        _scores = (tfidf_item @ _profiles.T).T  # пользователи x фильмы
        _parts.append(score_chunks_to_reco(_scores, test_users[_start:_end], R_test_users[_start:_end]))
    reco_tfidf = pd.concat(_parts, ignore_index=True)
    print("reco_tfidf:", reco_tfidf.shape)
    tfidf_item = None
    tfidf = None
    gc.collect()
    return (reco_tfidf,)


@app.cell(hide_code=True)
def embeddings(item_ids_all, items, review_text_by_item):

    from sentence_transformers import SentenceTransformer

    if EMB_CACHE.exists() and EMB_IDS_CACHE.exists():
        item_embeddings = np.load(EMB_CACHE)
        cached_ids = np.load(EMB_IDS_CACHE)
        assert np.array_equal(cached_ids, item_ids_all), "кэш эмбеддингов не по этим item_id"
        print("loaded cached embeddings:", item_embeddings.shape)
    else:
        docs = []
        for _, row in items.iterrows():
            doc = row["item_text"]
            review_text = review_text_by_item.get(int(row["item_id"]), "")
            if review_text:
                doc = doc + " Отзывы: " + review_text
            docs.append(doc)
        model = SentenceTransformer(MODEL_NAME, device=DEVICE, local_files_only=True)
        _t0 = time.time()
        item_embeddings = model.encode(
            docs, batch_size=64, normalize_embeddings=True, show_progress_bar=False,
            convert_to_numpy=True,
        )
        print(f"encoded {len(docs)} items in {time.time() - _t0:.1f}s -> {item_embeddings.shape}")
        np.save(EMB_CACHE, item_embeddings)
        np.save(EMB_IDS_CACHE, item_ids_all)
        print("cached:", EMB_CACHE)
    print("embedding norm (first 5):", np.linalg.norm(item_embeddings[:5], axis=1).round(4))
    model = None
    torch.cuda.empty_cache()
    gc.collect()
    print('GPU freed after encoding')
    return (item_embeddings,)


@app.cell(hide_code=True)
def transformer_content(
    R_test_users,
    W_test_users,
    item_embeddings,
    score_chunks_to_reco,
    test_users,
):

    _parts = []
    for _start in range(0, len(test_users), CHUNK):
        _end = min(_start + CHUNK, len(test_users))
        _profile = (W_test_users[_start:_end] @ item_embeddings)
        _nrm = np.linalg.norm(_profile, axis=1, keepdims=True)
        _profile = _profile / np.maximum(_nrm, 1e-9)
        _scores = _profile @ item_embeddings.T
        _parts.append(score_chunks_to_reco(_scores, test_users[_start:_end], R_test_users[_start:_end]))
    reco_transformer = pd.concat(_parts, ignore_index=True)
    print("reco_transformer:", reco_transformer.shape)
    return (reco_transformer,)


@app.cell(hide_code=True)
def hybrid(
    P_factors,
    Q_factors,
    R_test_users,
    W_test_users,
    item_embeddings,
    score_chunks_to_reco,
    test_users,
    user_ids_all,
):

    def _rank_pct(scores):
        return scores.argsort(axis=1).argsort(axis=1).astype(np.float32) / max(scores.shape[1] - 1, 1)

    _parts = []
    for _start in range(0, len(test_users), CHUNK):
        _end = min(_start + CHUNK, len(test_users))
        _test_pos = np.searchsorted(user_ids_all, test_users[_start:_end])
        _ials_scores = P_factors[_test_pos] @ Q_factors.T
        _profile = (W_test_users[_start:_end] @ item_embeddings)
        _profile = _profile / np.maximum(np.linalg.norm(_profile, axis=1, keepdims=True), 1e-9)
        _content_scores = _profile @ item_embeddings.T
        _combined = HYBRID_W_IALS * _rank_pct(_ials_scores) + (1 - HYBRID_W_IALS) * _rank_pct(_content_scores)
        _parts.append(score_chunks_to_reco(_combined, test_users[_start:_end], R_test_users[_start:_end]))
    reco_hybrid = pd.concat(_parts, ignore_index=True)
    print("reco_hybrid (w_ials =", HYBRID_W_IALS, "):", reco_hybrid.shape)
    gc.collect()
    return (reco_hybrid,)


@app.cell(hide_code=True)
def evaluation(
    evaluate_recos,
    item_ids_all,
    pop_by_item,
    reco_hybrid,
    reco_ials,
    reco_itemknn,
    reco_popular,
    reco_tfidf,
    reco_transformer,
    test_users,
    test_views,
):

    model_recos = {
        "Popular": reco_popular,
        "ItemKNN": reco_itemknn,
        "iALS": reco_ials,
        "TF-IDF": reco_tfidf,
        "Transformer": reco_transformer,
        "Hybrid": reco_hybrid,
    }
    rows = {}
    for _name, _reco in model_recos.items():
        rows[_name] = evaluate_recos(_reco, test_views, K=K, catalog_size=len(item_ids_all), popularity=pop_by_item)
    results = pd.DataFrame(rows).T.sort_values("Recall@K", ascending=False)
    print(f"K={K}, test views={len(test_views):,}, test users={len(test_users):,}")
    results.round(4).to_string()
    results
    return (model_recos,)


@app.cell(hide_code=True)
def demo(
    R_test_users,
    items,
    model_recos,
    test_users,
    test_views,
    train_views,
):

    demo_candidates = test_users[np.asarray(R_test_users.sum(axis=1)).ravel() >= 10]
    demo_user = int(demo_candidates[0]) if len(demo_candidates) else int(test_users[0])
    history = train_views[train_views["user_id"] == demo_user].sort_values("last_watch_dt").tail(8)
    print(f"Пользователь {demo_user}: история в train = {int((R_test_users[np.searchsorted(test_users, demo_user)] > 0).sum())}")
    print("Последние просмотры в train:")
    print(history.merge(items[["item_id", "title", "genres"]], on="item_id")
          [["last_watch_dt", "title", "total_dur", "watched_pct", "genres"]].to_string(index=False))
    demo_test_items = set(test_views.loc[test_views["user_id"] == demo_user, "item_id"])
    for _name in ["Popular", "ItemKNN", "iALS", "TF-IDF", "Transformer", "Hybrid"]:
        _top5 = model_recos[_name][model_recos[_name]["user_id"] == demo_user].sort_values("rank").head(5)
        _titles = items.set_index("item_id").loc[_top5["item_id"], "title"].tolist()
        _hits = [i in demo_test_items for i in _top5["item_id"]]
        print(f"{_name:12s} {' | '.join(_titles)}  hits in test: {sum(_hits)}/5")


@app.cell(hide_code=True)
def next_steps(mo):
    mo.md(r"""
    ## Что дальше (этапы 4–8 задания)

    - **SASRec / последовательные модели** на `last_watch_dt`.
    - **Ранжировщик второго этапа** (CatBoost, как блок 5 семинара) поверх генераторов
      Popular / ItemKNN / iALS / Transformer, с признаками рангов и скоров.
    - **Эстетические кластеры** из эмбеддингов отзывов (H1/H2/H3) и атлас эстетик —
      это уже не только точность, но и интерпретируемость.
    - **LLM zero-shot** на 300–500 примерах как sanity-check, не как основной сигнал.
    - Всё выше — только на `split == train` для текстов; тест взаимодействий не трогать.
    """)


if __name__ == "__main__":
    app.run()
