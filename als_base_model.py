import numpy as np
from implicit.als import AlternatingLeastSquares
from scipy.sparse import load_npz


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
    mat = load_npz("data/interactions_train.npz").tocsr()
    m = np.load("data/mappings.npz")
    unique_items = m["unique_items"]

    print(f"матрица: {mat.shape}, nnz: {mat.nnz}")

    model = AlternatingLeastSquares(
        factors=64,
        regularization=0.1,
        iterations=20,
        calculate_training_loss=True,
        use_gpu=False
    )
    model.fit(mat.T)

    prec = precision_k(model, mat, k=10)
    ndcg = ndcg_k(model, mat, k=10)

    print(f"precision@10: {prec:.4f}")
    print(f"ndcg@10: {ndcg:.4f}")


if __name__ == "__main__":
    main()
