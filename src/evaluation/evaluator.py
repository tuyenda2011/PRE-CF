"""Full-catalog evaluator and degree-stratified benchmark reporter."""
from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.evaluation.metrics import (
    compute_coverage_and_gini,
    compute_mean_log_popularity_array,
    compute_mostpop_overlap_arrays,
    compute_topk_metrics,
    per_user_ranking_arrays,
)
from src.utils.runtime import amp_context

EVALUATION_PROTOCOL = "profile_monitor_scoring_v5"

STRATA_DEFINITIONS: tuple[tuple[str, Callable[[np.ndarray], np.ndarray]], ...] = (
    ("n_u==1", lambda d: d == 1),
    ("n_u==2", lambda d: d == 2),
    ("n_u<=2", lambda d: (d >= 1) & (d <= 2)),
    ("3<=n_u<=5", lambda d: (d >= 3) & (d <= 5)),
    ("n_u>5", lambda d: d > 5),
    ("all", lambda d: np.ones_like(d, dtype=bool)),
)


class Evaluator:
    """Full-catalog Top-K evaluator masking seen history and inactive items."""

    MASK_VALUE: float = float("-inf")

    def __init__(
        self,
        mask_history_df: pd.DataFrame,
        eval_df: pd.DataFrame,
        num_users: int,
        num_items: int,
        k_list: tuple[int, ...] | list[int] = (10, 20),
        batch_size: int = 1024,
        candidate_items: set[int] | None = None,
        score_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        self.num_users = int(num_users)
        self.num_items = int(num_items)
        self.k_list = list(k_list)
        self.batch_size = int(batch_size)
        self.score_fn = score_fn

        self.train_history: dict[int, set[int]] = (
            mask_history_df.groupby("u_idx")["i_idx"].apply(set).to_dict()
        )
        eval_grouped = eval_df.groupby("u_idx")["i_idx"].apply(list).to_dict()
        self.eval_users: list[int] = sorted(int(u) for u in eval_grouped)
        self.ground_truth: list[list[int]] = [eval_grouped[u] for u in self.eval_users]
        self.single_targets: np.ndarray | None = (
            np.array([items[0] for items in self.ground_truth], dtype=np.int64)
            if all(len(items) == 1 for items in self.ground_truth)
            else None
        )

        if candidate_items is None:
            self.candidate_items = set(range(self.num_items))
            self.excluded_candidates: list[int] = []
        else:
            self.candidate_items = {int(i) for i in candidate_items}
            self.excluded_candidates = sorted(set(range(self.num_items)) - self.candidate_items)

        self._mask_source: Any = None
        self._mask_cache: dict[str, Any] = {}
        self._eligible_max_k: int = 0

    def _masks(self, device: torch.device):
        source = (self.batch_size, len(self.eval_users), len(self.excluded_candidates), id(self.train_history))
        if self._mask_source != source:
            self._mask_source = source
            self._mask_cache = {}
            self._eligible_max_k = 0
        key = str(device)
        if key not in self._mask_cache:
            excluded = (
                torch.tensor(self.excluded_candidates, dtype=torch.long, device=device)
                if self.excluded_candidates
                else None
            )
            users_tensor = torch.tensor(self.eval_users, dtype=torch.long, device=device)
            batches = []
            for start in range(0, len(self.eval_users), self.batch_size):
                seen_rows: list[int] = []
                seen_items: list[int] = []
                for row, u in enumerate(self.eval_users[start : start + self.batch_size]):
                    seen = self.train_history.get(u)
                    if seen:
                        seen_rows.extend([row] * len(seen))
                        seen_items.extend(seen)
                batches.append(
                    (
                        torch.tensor(seen_rows, dtype=torch.long, device=device),
                        torch.tensor(seen_items, dtype=torch.long, device=device),
                    )
                )
            self._mask_cache[key] = (excluded, users_tensor, batches)
        return self._mask_cache[key]

    @torch.no_grad()
    def get_predictions(
        self,
        final_user_embeds: torch.Tensor,
        final_item_embeds: torch.Tensor,
        device: torch.device,
        use_amp: bool = True,
    ) -> tuple[torch.Tensor, float]:
        """Score all evaluated users across the full catalog using bf16 Tensor Cores and in-place masking."""
        max_k = max(self.k_list)
        excluded_tensor, users_tensor, history_masks = self._masks(device)

        if max_k > self._eligible_max_k:
            candidates = self.candidate_items
            for user in self.eval_users:
                available = len(candidates) - len(candidates.intersection(self.train_history.get(user, set())))
                if available < max_k:
                    raise ValueError(f"User {user} has only {available} eligible candidates; need {max_k}")
            self._eligible_max_k = max_k

        all_topk: list[torch.Tensor] = []
        started = time.perf_counter()
        num_eval = len(self.eval_users)

        for batch_idx, offset in enumerate(range(0, num_eval, self.batch_size)):
            u_tensor = users_tensor[offset : offset + self.batch_size]
            with amp_context(device, enabled=use_amp):
                if self.score_fn is None:
                    scores = torch.matmul(final_user_embeds[u_tensor], final_item_embeds.T)
                else:
                    scores = self.score_fn(u_tensor, final_user_embeds, final_item_embeds)

            if scores.dtype not in (torch.float32, torch.float64):
                scores = scores.float()
            elif scores._base is not None or not scores.is_contiguous():
                scores = scores.clone()

            if excluded_tensor is not None:
                scores.index_fill_(1, excluded_tensor, self.MASK_VALUE)

            row_t, item_t = history_masks[batch_idx]
            if row_t.numel():
                scores[row_t, item_t] = self.MASK_VALUE

            _, topk_indices = torch.topk(scores, k=max_k, dim=1)
            all_topk.append(topk_indices)
            del scores

        # Transfer the compact result once, without a CPU barrier per batch.
        preds = torch.cat(all_topk, dim=0).cpu() if all_topk else torch.empty((0, max_k), dtype=torch.long)

        if device.type == "cuda":
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - started
        latency_ms = (elapsed / max(1, num_eval)) * 1000.0
        return preds, latency_ms

    @torch.no_grad()
    def evaluate(
        self,
        final_user_embeds: torch.Tensor,
        final_item_embeds: torch.Tensor,
        device: torch.device,
    ) -> tuple[dict[str, float], torch.Tensor, float]:
        """Return (overall_metrics, topk_predictions_cpu, latency_ms_per_user)."""
        preds, latency = self.get_predictions(final_user_embeds, final_item_embeds, device)
        metrics = compute_topk_metrics(self.ground_truth, preds, self.k_list, single_targets=self.single_targets)
        return metrics, preds, latency


def evaluate_stratified_predictions(
    predictions: torch.Tensor | np.ndarray,
    evaluator: Evaluator,
    user_train_degrees: np.ndarray,
    retained_item_counts: np.ndarray,
    full_item_counts: np.ndarray | None = None,
    mostpop_predictions: torch.Tensor | np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute overall and degree-stratified metrics, coverage, log-popularity, and MostPop overlap."""
    pred_np = (
        predictions.detach().cpu().numpy()
        if isinstance(predictions, torch.Tensor)
        else np.asarray(predictions)
    ).astype(np.int64, copy=False)

    eval_users_arr = np.asarray(evaluator.eval_users, dtype=np.int64)
    degrees = user_train_degrees[eval_users_arr]

    if evaluator.single_targets is not None:
        user_metrics = per_user_ranking_arrays(pred_np, evaluator.single_targets, tuple(evaluator.k_list))
    else:
        # Fallback for multi-target eval splits
        user_metrics = {}
        for k in evaluator.k_list:
            for name in ("NDCG", "Recall", "MRR"):
                user_metrics[f"{name}@{k}"] = np.array(
                    [
                        compute_topk_metrics([gt], pred_np[idx : idx + 1], [k])[f"{name}@{k}"]
                        for idx, gt in enumerate(evaluator.ground_truth)
                    ],
                    dtype=np.float64,
                )

    log_pop_ret = compute_mean_log_popularity_array(pred_np, retained_item_counts, k=20)
    log_pop_full = (
        compute_mean_log_popularity_array(pred_np, full_item_counts, k=20)
        if full_item_counts is not None
        else log_pop_ret
    )

    overlap_arr: np.ndarray | None = None
    jaccard_arr: np.ndarray | None = None
    if mostpop_predictions is not None:
        overlap_arr, jaccard_arr = compute_mostpop_overlap_arrays(pred_np, mostpop_predictions, k=20)

    strata_report: dict[str, dict[str, Any]] = {}
    for stratum_name, mask_fn in STRATA_DEFINITIONS:
        mask = mask_fn(degrees)
        n_sub = int(mask.sum())
        if n_sub == 0:
            strata_report[stratum_name] = {"n_users": 0}
            continue
        cov20, gini20 = compute_coverage_and_gini(
            pred_np[mask],
            evaluator.num_items,
            k=20,
            catalog_items=evaluator.candidate_items,
        )
        entry: dict[str, Any] = {
            "n_users": n_sub,
            **{metric_name: float(values[mask].mean()) for metric_name, values in user_metrics.items()},
            "Coverage@20": cov20,
            "Gini@20": gini20,
            "MeanLogPopRetained@20": float(log_pop_ret[mask].mean()),
            "MeanLogPopFull@20": float(log_pop_full[mask].mean()),
        }
        if overlap_arr is not None and jaccard_arr is not None:
            entry["MostPopOverlap@20"] = float(overlap_arr[mask].mean())
            entry["MostPopJaccard@20"] = float(jaccard_arr[mask].mean())
        strata_report[stratum_name] = entry

    return {
        "overall": strata_report["all"],
        "strata": strata_report,
        "per_user": user_metrics,
        "eval_users": eval_users_arr,
        "eval_user_degrees": degrees,
    }
