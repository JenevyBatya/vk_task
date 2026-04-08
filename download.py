from huggingface_hub import hf_hub_download
from pathlib import Path
import numpy as np
import polars as pl
from scipy.sparse import coo_matrix, save_npz


def load_week(week: int) -> pl.DataFrame:
    path = Path(f"data/VK-LSVD/subsamples/up0.001_ip0.001/train/week_{week:02d}.parquet")
    df = pl.read_parquet(path)
    print(f"week_{week:02d}, строк: {df.height}")
    return df


def download_vklsvd():
    files = []

    for i in range(10):
        files.append(f"subsamples/up0.001_ip0.001/train/week_{i:02d}.parquet")

    files.append("subsamples/up0.001_ip0.001/validation/week_25.parquet")

    files.extend([
        "metadata/item_embeddings.npz",
        "metadata/items_metadata.parquet",
        "metadata/users_metadata.parquet"
    ])

    for file in files:
        hf_hub_download(
            repo_id="deepvk/VK-LSVD",
            repo_type="dataset",
            filename=file,
            local_dir="data/VK-LSVD"
        )


if __name__ == "__main__":
    download_vklsvd()

    dfs = [load_week(i) for i in range(10)]
    df = pl.concat(dfs)
    print(f"всего строк: {df.height}")
    df = df.select([
        pl.col("user_id"),
        pl.col("item_id"),
        pl.col("like").cast(pl.Int8),
        pl.col("share").cast(pl.Int8),
        pl.col("bookmark").cast(pl.Int8),
    ])
    df = (
        df.with_columns(
            (pl.col("like") + pl.col("share") + pl.col("bookmark")).alias("inter_raw")
        )
        .with_columns(
            pl.when(pl.col("inter_raw") > 0)
            .then(1)
            .otherwise(0)
            .alias("interaction")
        )
        .filter(pl.col("interaction") == 1)
    )

    user_ids = df["user_id"].to_numpy()
    item_ids = df["item_id"].to_numpy()

    unique_users, user_idx = np.unique(user_ids, return_inverse=True)
    unique_items, item_idx = np.unique(item_ids, return_inverse=True)

    print(f"unique users: {unique_users.shape[0]}")
    print(f"unique items: {unique_items.shape[0]}")

    data = np.ones(df.height, dtype=np.float32)

    mat = coo_matrix(
        (data, (user_idx, item_idx)),
        shape=(unique_users.shape[0], unique_items.shape[0]),
        dtype=np.float32
    ).tocsr()

    print(f"матрица: {mat.shape}, nnz: {mat.nnz}")

    Path("data").mkdir(exist_ok=True)

    save_npz("data/interactions_train.npz", mat)
    np.savez(
        "data/mappings.npz",
        unique_users=unique_users,
        unique_items=unique_items,
    )
