import numpy as np
from implicit.als import AlternatingLeastSquares
from scipy.sparse import load_npz, csr_matrix, vstack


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

    # print(f"матрица: {user_item.shape}, nnz: {user_item.nnz}")

    emb = np.load("data/VK-LSVD/metadata/item_embeddings.npz")

    item_id = emb["item_id"]
    item_vec = emb["embedding"]

    id_to_idx = {int(i): idx for idx, i in enumerate(item_id)}

    item_emb = np.zeros((len(unique_items), item_vec.shape[1]), dtype=np.float32)

    for i, it in enumerate(unique_items):
        j = id_to_idx.get(int(it))
        if j is not None:
            item_emb[i] = item_vec[j]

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
