"""Ranking accuracy, popularity-collapse overlap, log-popularity, and coverage metrics."""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import torch


def compute_topk_metrics(
    pos_items_list: list[list[int]],
    topk_predictions: torch.Tensor | np.ndarray,
    k_list: tuple[int, ...] | list[int] = (10, 20),
    *, single_targets: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute standard ranking accuracy metrics (Recall@K, NDCG@K, MRR@K)."""
    max_k = max(k_list)
    pred_np = (
        topk_predictions[:, :max_k].detach().cpu().numpy()
        if isinstance(topk_predictions, torch.Tensor)
        else np.asarray(topk_predictions)[:, :max_k]
    )
    predictions = np.asarray(pred_np, dtype=np.int64)
    num_users = len(pos_items_list)
    if predictions.shape[0] < num_users:
        raise ValueError("One prediction row is required per ground-truth user")
    predictions = predictions[:num_users]

    results: dict[str, float] = {}
    if single_targets is not None and num_users:
        hits = predictions == single_targets[:, None]
        counts = np.ones(num_users, dtype=np.int64)
    else:
        lengths = np.fromiter((len(items) for items in pos_items_list), dtype=np.int64, count=num_users)
        if not lengths.any():
            for k in k_list:
                results.update({f"Recall@{k}": 0.0, f"NDCG@{k}": 0.0, f"MRR@{k}": 0.0})
            return results

        items = np.fromiter(
            (item for user_items in pos_items_list for item in user_items),
            dtype=np.int64,
            count=int(lengths.sum()),
        )
        width = int(max(predictions.max(initial=0), items.max())) + 1
        target_keys = np.unique(np.repeat(np.arange(num_users, dtype=np.int64), lengths) * width + items)
        target_counts = np.bincount(target_keys // width, minlength=num_users)
        valid = target_counts > 0
        prediction_keys = np.arange(num_users, dtype=np.int64)[:, None] * width + predictions
        hits = np.isin(prediction_keys, target_keys)[valid]
        counts = target_counts[valid]

    recall_dtype = (np.float32(1) / 1).dtype
    for k in k_list:
        hits_k = hits[:, :k].astype(np.float32)
        discount = 1.0 / np.log2(np.arange(2, k + 2))
        dcg = np.sum(hits_k * discount, axis=1)
        idcg = np.array([np.sum(discount[:n]) for n in range(k + 1)])[np.minimum(counts, k)]
        first = np.where(hits_k.any(axis=1), hits_k.argmax(axis=1) + 1, np.inf)
        recall = hits_k.sum(axis=1, dtype=np.float32).astype(recall_dtype) / counts.astype(recall_dtype)
        results[f"Recall@{k}"] = float(np.mean(recall.astype(recall_dtype)))
        results[f"NDCG@{k}"] = float(np.mean(dcg / idcg))
        results[f"MRR@{k}"] = float(np.mean(1.0 / first))

    return results


def per_user_ranking_arrays(
    predictions: np.ndarray | torch.Tensor,
    targets: np.ndarray | list[int],
    k_list: tuple[int, ...] = (10, 20),
) -> dict[str, np.ndarray]:
    """Compute exact per-user metric vectors for single-target evaluation cohorts."""
    pred_np = (
        predictions.detach().cpu().numpy()
        if isinstance(predictions, torch.Tensor)
        else np.asarray(predictions)
    ).astype(np.int64, copy=False)
    tgt_np = np.asarray(targets, dtype=np.int64)
    if pred_np.ndim != 2 or tgt_np.ndim != 1 or pred_np.shape[0] != len(tgt_np):
        raise ValueError("predictions must be (N, max_k) and targets must be (N,)")

    max_k = max(k_list)
    if pred_np.shape[1] < max_k:
        raise ValueError(f"predictions has {pred_np.shape[1]} columns; need >= {max_k}")

    hits_full = pred_np[:, :max_k] == tgt_np[:, None]
    out: dict[str, np.ndarray] = {}
    for k in k_list:
        hits_k = hits_full[:, :k]
        discount = 1.0 / np.log2(np.arange(2, k + 2, dtype=np.float64))
        out[f"NDCG@{k}"] = (hits_k @ discount).astype(np.float64)
        out[f"Recall@{k}"] = hits_k.sum(axis=1).astype(np.float64)
        first = np.where(hits_k.any(axis=1), hits_k.argmax(axis=1) + 1.0, np.inf)
        out[f"MRR@{k}"] = (1.0 / first).astype(np.float64)
    return out


def compute_mostpop_overlap_arrays(
    predictions: np.ndarray | torch.Tensor,
    mostpop_predictions: np.ndarray | torch.Tensor,
    k: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized per-user Top-K overlap fraction |R_u cap P_u|/K and Jaccard |R_u cap P_u|/|R_u cup P_u|."""
    pred_np = (
        predictions.detach().cpu().numpy()
        if isinstance(predictions, torch.Tensor)
        else np.asarray(predictions)
    )[:, :k].astype(np.int64, copy=False)
    pop_np = (
        mostpop_predictions.detach().cpu().numpy()
        if isinstance(mostpop_predictions, torch.Tensor)
        else np.asarray(mostpop_predictions)
    )[:, :k].astype(np.int64, copy=False)

    if pred_np.shape != pop_np.shape:
        raise ValueError(f"Shape mismatch between predictions {pred_np.shape} and MostPop {pop_np.shape}")
    if len(pred_np) == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    # Encode (user_row, item_id) into unique 64-bit keys for O(N*K log(N*K)) vectorized intersection
    width = int(max(pred_np.max(initial=0), pop_np.max(initial=0))) + 1
    rows = np.arange(len(pred_np), dtype=np.int64)[:, None] * width
    pred_keys = (rows + pred_np).ravel()
    pop_keys = np.sort((rows + pop_np).ravel())

    idx = np.searchsorted(pop_keys, pred_keys)
    idx_clamped = np.minimum(idx, len(pop_keys) - 1)
    matched = (pop_keys[idx_clamped] == pred_keys).reshape(pred_np.shape)
    inter_counts = matched.sum(axis=1).astype(np.float64)
    overlap = inter_counts / float(k)
    union_counts = np.maximum(1.0, 2.0 * float(k) - inter_counts)
    jaccard = inter_counts / union_counts
    return overlap, jaccard


def compute_mean_log_popularity_array(
    predictions: np.ndarray | torch.Tensor,
    item_counts: np.ndarray,
    k: int = 20,
) -> np.ndarray:
    """Compute per-user mean log-popularity: (1/K) sum_{i in TopK(u)} ln(1 + count(i))."""
    pred_np = (
        predictions.detach().cpu().numpy()
        if isinstance(predictions, torch.Tensor)
        else np.asarray(predictions)
    )[:, :k].astype(np.int64, copy=False)
    log_pop = np.log1p(np.asarray(item_counts, dtype=np.float64))
    return log_pop[pred_np].mean(axis=1)


def compute_coverage_and_gini(
    topk_predictions: torch.Tensor | np.ndarray,
    num_total_items: int,
    k: int = 20,
    catalog_items: Iterable[int] | None = None,
) -> tuple[float, float]:
    """Compute active-catalog Coverage@K and Gini@K concentration index."""
    preds_k = (
        topk_predictions[:, :k].detach().cpu().numpy()
        if isinstance(topk_predictions, torch.Tensor)
        else np.asarray(topk_predictions)[:, :k]
    ).ravel()
    if preds_k.size == 0:
        return 0.0, 0.0
    unique_items, counts = np.unique(preds_k, return_counts=True)

    if catalog_items is not None:
        catalog_set = {int(x) for x in catalog_items}
        catalog = sorted(catalog_set)
        if not set(unique_items.tolist()).issubset(catalog_set):
            raise ValueError("Recommendations contain items outside the eligible active catalog")
        count_map = dict(zip(unique_items.tolist(), counts.tolist()))
        full_counts = np.array([count_map.get(item, 0) for item in catalog], dtype=np.float64)
        n = len(catalog)
    else:
        full_counts = np.zeros(num_total_items, dtype=np.float64)
        full_counts[unique_items] = counts
        n = num_total_items

    coverage = float(len(unique_items) / float(n)) if n > 0 else 0.0
    sorted_counts = np.sort(full_counts)
    sum_counts = float(np.sum(sorted_counts))
    if sum_counts == 0.0 or n == 0:
        gini = 0.0
    else:
        index = np.arange(1, n + 1, dtype=np.float64)
        gini = float((2.0 * np.sum(index * sorted_counts) - (n + 1.0) * sum_counts) / (n * sum_counts))
    return coverage, gini
