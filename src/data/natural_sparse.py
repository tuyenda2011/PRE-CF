"""Natural-sparsity Amazon Reviews 2023 (0-core) dataset downloader and chronological splitter.

Implements Section 5 of RESEARCH_PLAN_V2.md:
- Raw 0-core rating-only benchmark from McAuley Lab (Amazon Reviews 2023), non-Electronics category.
- Positive rating filter (>= 4.0 stars by default) + (user, item) deduplication.
- Asymmetric bipartite core filter: items >= 5 interactions, users >= 3 interactions.
- Chronological per-user leave-last-two split: penultimate -> val, final -> test, rest -> train.
  Users with 3 or 4 total interactions naturally have 1 or 2 training interactions (n_u in {1, 2}).
- Enforces selection criteria: <= 100k active items and >= 10k warm test users with n_u in {1, 2}.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from src.data.dataset import warm_cohort
from src.utils.io import write_json

AMAZON_2023_0CORE_BASE_URL = (
    "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/benchmark/0core/rating_only"
)


def download_amazon2023_0core_csv(
    category: str,
    raw_dir: Path | str,
    timeout: int = 300,
) -> Path:
    """Download `<Category>.csv.gz` from Amazon Reviews 2023 0-core rating_only benchmark."""
    if category.lower() == "electronics":
        raise ValueError("Natural sparsity dataset must use a category other than Electronics")
    folder = Path(raw_dir)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{category}.csv.gz"
    if target.is_file() and target.stat().st_size > 0:
        return target

    url = f"{AMAZON_2023_0CORE_BASE_URL}/{category}.csv.gz"
    tmp = target.with_suffix(".csv.gz.part")
    with requests.get(url, stream=True, timeout=timeout) as response:
        response.raise_for_status()
        with tmp.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1 << 20):
                if chunk:
                    handle.write(chunk)
    tmp.replace(target)
    return target


def asymmetric_bipartite_core_filter(
    df: pd.DataFrame,
    min_user_interactions: int = 3,
    min_item_interactions: int = 5,
    max_rounds: int = 50,
) -> tuple[pd.DataFrame, int]:
    """Iteratively filter items (< min_item_interactions) and users (< min_user_interactions) until convergence."""
    current = df.copy()
    rounds = 0
    for rounds in range(1, max_rounds + 1):
        before = len(current)
        item_counts = current["parent_asin"].value_counts()
        valid_items = item_counts[item_counts >= min_item_interactions].index
        current = current.loc[current["parent_asin"].isin(valid_items)]

        user_counts = current["user_id"].value_counts()
        valid_users = user_counts[user_counts >= min_user_interactions].index
        current = current.loc[current["user_id"].isin(valid_users)]

        if len(current) == before:
            break
    return current.reset_index(drop=True), rounds


def _deterministic_tie_key(users: pd.Series, items: pd.Series, seed: int = 42) -> np.ndarray:
    """Deterministic tie-breaker for identical timestamps within a user history."""
    out = np.empty(len(users), dtype=np.uint64)
    for idx, (u, it) in enumerate(zip(users.astype(str), items.astype(str))):
        digest = hashlib.blake2b(f"{seed}:{u}:{it}".encode("utf-8"), digest_size=8).digest()
        out[idx] = int.from_bytes(digest, "little", signed=False)
    return out


def build_natural_sparse_dataset(
    raw_csv_path: Path | str,
    output_dir: Path | str,
    category: str,
    min_rating: float = 4.0,
    min_user_interactions: int = 3,
    min_item_interactions: int = 5,
    seed: int = 42,
    max_items_criterion: int = 105_000,
    min_short_test_users_criterion: int = 10_000,
    enforce_criteria: bool = True,
) -> dict[str, Any]:
    """Process a raw 0-core rating CSV into canonical train/val/test parquet splits."""
    df = pd.read_csv(
        raw_csv_path,
        usecols=["user_id", "parent_asin", "rating", "timestamp"],
        dtype={"user_id": "string", "parent_asin": "string", "rating": "float32", "timestamp": "int64"},
    )
    raw_interactions = int(len(df))
    df = df.dropna(subset=["user_id", "parent_asin", "rating", "timestamp"])
    df = df.loc[df["rating"] >= min_rating].copy()
    positive_interactions = int(len(df))

    # Deduplicate (user_id, parent_asin) keeping earliest timestamp
    df = df.sort_values(["user_id", "parent_asin", "timestamp"], kind="mergesort")
    df = df.drop_duplicates(["user_id", "parent_asin"], keep="first").reset_index(drop=True)

    filtered, filter_rounds = asymmetric_bipartite_core_filter(
        df,
        min_user_interactions=min_user_interactions,
        min_item_interactions=min_item_interactions,
    )
    if filtered.empty:
        raise ValueError(f"Category {category} became empty after ({min_user_interactions},{min_item_interactions})-core filter")

    # Contiguous 0-based IDs sorted lexicographically for reproducibility
    unique_users = np.sort(filtered["user_id"].unique())
    unique_items = np.sort(filtered["parent_asin"].unique())
    user_to_idx = pd.Series(np.arange(len(unique_users), dtype=np.int64), index=unique_users)
    item_to_idx = pd.Series(np.arange(len(unique_items), dtype=np.int64), index=unique_items)

    filtered["u_idx"] = filtered["user_id"].map(user_to_idx).to_numpy(dtype=np.int64)
    filtered["i_idx"] = filtered["parent_asin"].map(item_to_idx).to_numpy(dtype=np.int64)
    filtered["_tie"] = _deterministic_tie_key(filtered["user_id"], filtered["parent_asin"], seed=seed)

    # Sort chronologically within each user; last -> test, penultimate -> val, earlier -> train
    filtered = filtered.sort_values(["u_idx", "timestamp", "_tie", "i_idx"], kind="mergesort").reset_index(drop=True)
    group_sizes = filtered.groupby("u_idx")["i_idx"].transform("size").to_numpy()
    pos_in_user = filtered.groupby("u_idx").cumcount().to_numpy()

    is_test = pos_in_user == (group_sizes - 1)
    is_val = pos_in_user == (group_sizes - 2)
    is_train = ~(is_test | is_val)

    cols = ["u_idx", "i_idx", "timestamp"]
    train_df = filtered.loc[is_train, cols].reset_index(drop=True)
    val_df = filtered.loc[is_val, cols].reset_index(drop=True)
    test_df = filtered.loc[is_test, cols].reset_index(drop=True)

    num_users = int(len(unique_users))
    num_items = int(len(unique_items))
    user_train_deg = np.bincount(train_df["u_idx"].to_numpy(dtype=np.int64), minlength=num_users)
    warm_test, test_cohort = warm_cohort(train_df, test_df)
    warm_val, val_cohort = warm_cohort(train_df, val_df)

    warm_test_degrees = user_train_deg[warm_test["u_idx"].to_numpy(dtype=np.int64)]
    short_test_users = int(np.sum((warm_test_degrees >= 1) & (warm_test_degrees <= 2)))
    n1_test_users = int(np.sum(warm_test_degrees == 1))
    n2_test_users = int(np.sum(warm_test_degrees == 2))
    n3_5_test_users = int(np.sum((warm_test_degrees >= 3) & (warm_test_degrees <= 5)))
    ngt5_test_users = int(np.sum(warm_test_degrees > 5))

    stats = {
        "dataset_name": f"amazon2023_{category.lower()}_0core",
        "category": category,
        "min_rating": float(min_rating),
        "min_user_interactions": int(min_user_interactions),
        "min_item_interactions": int(min_item_interactions),
        "filter_rounds": int(filter_rounds),
        "raw_interactions": raw_interactions,
        "positive_interactions": positive_interactions,
        "filtered_interactions": int(len(filtered)),
        "num_users": num_users,
        "num_items": num_items,
        "train_edges": int(len(train_df)),
        "val_edges": int(len(val_df)),
        "test_edges": int(len(test_df)),
        "mean_train_user_degree": float(user_train_deg.mean()),
        "median_train_user_degree": float(np.median(user_train_deg)),
        "warm_val": val_cohort,
        "warm_test": test_cohort,
        "warm_test_by_train_degree": {
            "n_u==1": n1_test_users,
            "n_u==2": n2_test_users,
            "n_u<=2": short_test_users,
            "3<=n_u<=5": n3_5_test_users,
            "n_u>5": ngt5_test_users,
        },
        "criteria_passed": bool(
            num_items <= max_items_criterion and short_test_users >= min_short_test_users_criterion
        ),
    }

    if enforce_criteria and not stats["criteria_passed"]:
        raise ValueError(
            f"Category {category} failed the dataset size criteria: num_items={num_items} "
            f"(max {max_items_criterion}), test users with n_u<=2 = {short_test_users} "
            f"(min {min_short_test_users_criterion})"
        )

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    train_df.to_parquet(out_path / "train.parquet", index=False)
    val_df.to_parquet(out_path / "val.parquet", index=False)
    test_df.to_parquet(out_path / "test.parquet", index=False)
    write_json(out_path / "stats.json", stats)
    return stats
