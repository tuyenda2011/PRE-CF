"""Dataset loaders and warm-cohort evaluation protocol builders."""
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.sparsity import create_sparse_train_set


@dataclass
class DatasetSplit:
    """Canonical representation of a train/val/test implicit-feedback benchmark."""

    name: str
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    num_users: int
    num_items: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class DensityProtocol:
    """Prepared split, candidate catalog, masks, and user degrees at a given retention density."""

    dataset_name: str
    density: float
    density_seed: int
    num_users: int
    num_items: int
    full_train_df: pd.DataFrame
    train_df: pd.DataFrame
    warm_val_df: pd.DataFrame
    warm_test_df: pd.DataFrame
    val_mask_df: pd.DataFrame
    test_mask_df: pd.DataFrame
    candidate_items: set[int]
    user_train_degrees: np.ndarray
    val_cohort_info: dict[str, Any]
    test_cohort_info: dict[str, Any]


def warm_cohort(train_df: pd.DataFrame, evaluation_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Filter evaluation targets to users and items present in the retained training graph."""
    users = set(train_df["u_idx"].unique())
    items = set(train_df["i_idx"].unique())
    warm_item = evaluation_df["i_idx"].isin(items)
    warm_user = evaluation_df["u_idx"].isin(users)
    warm = evaluation_df.loc[warm_item & warm_user].copy().reset_index(drop=True)
    report = {
        "total_targets": int(len(evaluation_df)),
        "warm_targets": int(len(warm)),
        "cold_item_targets": int((~warm_item).sum()),
        "cold_item_rate": float((~warm_item).mean()) if len(evaluation_df) else 0.0,
        "unique_cold_items": int(evaluation_df.loc[~warm_item, "i_idx"].nunique()),
        "users_without_train_history": int(evaluation_df.loc[~warm_user, "u_idx"].nunique()),
        "evaluable_users": int(warm["u_idx"].nunique()),
        "user_coverage": float(warm["u_idx"].nunique() / max(1, len(users))),
    }
    return warm, report


def load_dataset_split(data_dir: Path | str, name: str | None = None) -> DatasetSplit:
    """Load a processed dataset directory containing train/val/test.parquet and mappings/stats."""
    folder = Path(data_dir)
    if not folder.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {folder}")

    train_df = pd.read_parquet(folder / "train.parquet")
    val_df = pd.read_parquet(folder / "val.parquet")
    test_df = pd.read_parquet(folder / "test.parquet")

    stats: dict[str, Any] = {}
    mappings_path = folder / "mappings.pkl"
    stats_path = folder / "stats.json"
    if stats_path.is_file():
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
    elif mappings_path.is_file():
        with mappings_path.open("rb") as stream:
            payload = pickle.load(stream)  # noqa: S301 - verified local benchmark artifact
        stats = dict(payload.get("stats", {}))

    if "num_users" in stats and "num_items" in stats:
        num_users = int(stats["num_users"])
        num_items = int(stats["num_items"])
    else:
        max_u = max(int(df["u_idx"].max()) for df in (train_df, val_df, test_df) if not df.empty)
        max_i = max(int(df["i_idx"].max()) for df in (train_df, val_df, test_df) if not df.empty)
        num_users = max_u + 1
        num_items = max_i + 1

    return DatasetSplit(
        name=name or folder.name,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        num_users=num_users,
        num_items=num_items,
        metadata=stats,
    )


def prepare_density_protocol(
    split: DatasetSplit,
    density: float = 1.0,
    density_seed: int = 42,
) -> DensityProtocol:
    """Construct the exact evaluation protocol for a given training edge retention density."""
    train_df = create_sparse_train_set(split.train_df, sparsity_ratio=density, seed=density_seed)
    warm_val_df, val_info = warm_cohort(train_df, split.val_df)
    warm_test_df, test_info = warm_cohort(train_df, split.test_df)

    # Validation masks full-train history; Test masks full-train + validation item.
    val_mask_df = split.train_df[["u_idx", "i_idx"]].copy()
    test_mask_df = pd.concat(
        [split.train_df[["u_idx", "i_idx"]], split.val_df[["u_idx", "i_idx"]]],
        ignore_index=True,
    )
    candidate_items = set(train_df["i_idx"].astype(int).unique().tolist())
    user_degrees = np.bincount(train_df["u_idx"].to_numpy(dtype=np.int64), minlength=split.num_users)

    return DensityProtocol(
        dataset_name=split.name,
        density=float(density),
        density_seed=int(density_seed),
        num_users=split.num_users,
        num_items=split.num_items,
        full_train_df=split.train_df,
        train_df=train_df,
        warm_val_df=warm_val_df,
        warm_test_df=warm_test_df,
        val_mask_df=val_mask_df,
        test_mask_df=test_mask_df,
        candidate_items=candidate_items,
        user_train_degrees=user_degrees,
        val_cohort_info=val_info,
        test_cohort_info=test_info,
    )
