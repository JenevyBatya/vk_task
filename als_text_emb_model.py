import numpy as np
import polars as pl
from implicit.als import AlternatingLeastSquares
from scipy.sparse import load_npz, csr_matrix, vstack
from sentence_transformers import SentenceTransformer


def duration_text(sec):
    if sec < 10:
        return "very short video"
    elif sec < 25:
        return "short video"
    elif sec < 45:
        return "medium-length video"
    elif sec < 90:
        return "long video"
    else:
        return "very long video"


def popularity_text(rank, total):
    q = rank / total
    if q < 0.10:
        return "very high popularity"
    elif q < 0.30:
        return "high popularity"
    elif q < 0.70:
        return "medium popularity"
    elif q < 0.90:
        return "low popularity"
    else:
        return "very low popularity"


def recommend(model, user_id, k=10):
    user_vec = model.item_factors[user_id]
    scores = model.user_factors @ user_vec

    idx = np.argsort(-scores)[:k]
    vals = [scores[i] for i in idx]
    return idx, vals


def precision_k(model, user_items, k=10):
    vals = []
    for u in range(user_items.shape[0]):
        true_items = set(user_items[u].indices)
        if not true_items:
            continue

        rec, _ = recommend(model, u, k=k)
        hits = len(set(rec) & true_items)
        vals.append(hits / k)

    return float(np.mean(vals))


def ndcg_k(model, user_items, k=10):
    vals = []
    for u in range(user_items.shape[0]):
        true_items = set(user_items[u].indices)
        if not true_items:
            continue

        rec, _ = recommend(model, u, k=k)

        dcg = 0.0
        for i, item in enumerate(rec):
            if item in true_items:
                dcg += 1 / np.log2(i + 2)

        ideal = min(len(true_items), k)
        idcg = sum(1 / np.log2(i + 2) for i in range(ideal))

        vals.append(dcg / idcg if idcg > 0 else 0.0)

    return float(np.mean(vals))


def main():
    user_item = load_npz("data/interactions_train.npz").tocsr()
    m = np.load("data/mappings.npz")
    unique_items = m["unique_items"]

    print(f"матрица: {user_item.shape}, nnz: {user_item.nnz}")

    items = pl.read_parquet("data/VK-LSVD/metadata/items_metadata.parquet")
    items = items.filter(pl.col("item_id").is_in(unique_items))
    items = items.sort("item_id")

    texts = []
    total = len(items)

    for row in items.iter_rows(named=True):
        text = (
            f"{duration_text(row['duration'])} "
            f"by author {row['author_id']}. "
            f"Popularity: {popularity_text(row['train_interactions_rank'], total)}."
        )
        texts.append(text)

    # 12 версию не брать, фигня
    # all-MiniLM-L6-v2 +-
    # paraphrase-MiniLM-L3-v2 +-
    # all-mpnet-base-v2 -
    model_emb = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    item_emb = model_emb.encode(
        texts,
        batch_size=64,
        convert_to_numpy=True,
        show_progress_bar=True
    ).astype(np.float32)

    print(f"embeddings: {item_emb.shape}")

    norm = np.max(np.abs(item_emb), axis=0, keepdims=True) + 1e-8
    item_emb_norm = item_emb / norm

    virtual = csr_matrix(item_emb_norm.T)

    print(f"virtual: {virtual.shape}")

    full = vstack([user_item, virtual])

    print(f"augmented: {full.shape}")

    model = AlternatingLeastSquares(
        factors=64,
        iterations=20,
        regularization=0.1,
        use_gpu=False
    )
    model.fit(full.T)

    prec = precision_k(model, user_item, k=10)
    ndcg = ndcg_k(model, user_item, k=10)

    print(f"precision@10: {prec:.4f}")
    print(f"ndcg@10: {ndcg:.4f}")


if __name__ == "__main__":
    main()
