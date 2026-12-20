"""Coverage-preserving training sparsity protocol (identical to canonical DFHF benchmark)."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def create_sparse_train_set(
    train_df: pd.DataFrame,
    sparsity_ratio: float = 1.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Sample an exact fraction of training edges while preserving user/item graph coverage.

    Validation and Test splits remain untouched. Matches the original repository's
    `create_sparse_train_set` edge-for-edge so all results are directly comparable.
    """
    if not 0 < sparsity_ratio <= 1.0:
        raise ValueError("sparsity_ratio must be in (0, 1]")

    required_columns = {"u_idx", "i_idx"}
    missing = required_columns - set(train_df.columns)
    if missing:
        raise ValueError(f"train_df is missing required columns: {sorted(missing)}")

    base = train_df.drop_duplicates(["u_idx", "i_idx"]).reset_index(drop=True)
    if sparsity_ratio == 1.0 or base.empty:
        return base.copy()

    has_timestamp = "timestamp" in train_df.columns
    rng = np.random.default_rng(seed)
    ranked = base.copy()
    ranked["_edge_id"] = np.arange(len(ranked))
    ranked["_sample_order"] = rng.random(len(ranked))

    # Deterministic graph-covering core: 1 edge per item, then 1 edge per uncovered user.
    random_order = ranked.sort_values("_sample_order", kind="mergesort")
    item_cover = random_order.drop_duplicates("i_idx", keep="first")
    covered_users = set(item_cover["u_idx"])
    user_cover = random_order.loc[
        ~random_order["u_idx"].isin(covered_users)
    ].drop_duplicates("u_idx", keep="first")
    coverage_ids = set(item_cover["_edge_id"]) | set(user_cover["_edge_id"])

    target_edges = max(1, int(round(len(base) * sparsity_ratio)))
    retained_edges = max(target_edges, len(coverage_ids))
    if retained_edges > target_edges:
        logger.warning(
            "Requested ratio %.2f%% is below the %d-edge coverage floor; keeping %.2f%%.",
            sparsity_ratio * 100.0,
            len(coverage_ids),
            retained_edges / len(base) * 100.0,
        )

    additional_needed = retained_edges - len(coverage_ids)
    additional_ids = random_order.loc[
        ~random_order["_edge_id"].isin(coverage_ids), "_edge_id"
    ].head(additional_needed)
    selected_ids = coverage_ids | set(additional_ids)
    sampled = ranked.loc[ranked["_edge_id"].isin(selected_ids)].drop(
        columns=["_edge_id", "_sample_order"]
    )

    sort_cols = ["u_idx"] + (["timestamp"] if has_timestamp else [])
    return sampled.sort_values(by=sort_cols, kind="mergesort").reset_index(drop=True)
