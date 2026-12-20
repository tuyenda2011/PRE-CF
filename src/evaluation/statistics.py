"""Paired user bootstrap, Holm step-down correction, and the (T1)-(T3) checks used during development."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from typing import Any

import numpy as np


def holm_adjust(p_values: list[float] | np.ndarray) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values within a family of hypotheses."""
    values = np.asarray(p_values, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all() or np.any((values < 0.0) | (values > 1.0)):
        raise ValueError("Expected finite p-values in [0, 1]")
    if len(values) == 0:
        return []
    order = np.argsort(values, kind="stable")
    adjusted = np.empty_like(values)
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate(values[order] * np.arange(len(values), 0, -1)))
    return adjusted.tolist()


def paired_bootstrap(
    reference_a: np.ndarray,
    proposed_b: np.ndarray,
    *,
    repeats: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired user bootstrap for Delta = mean(B - A).

    Uses multinomial resampling over distinct paired differences (mathematically identical
    to user-with-replacement resampling without allocating a repeats x N_users matrix).
    Returns 95% percentile CI, right-tailed p_one_sided (H1: B > A), and two-sided p_two_sided.
    """
    a = np.asarray(reference_a, dtype=np.float64)
    b = np.asarray(proposed_b, dtype=np.float64)
    if a.ndim != 1 or a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Invalid paired bootstrap arrays")
    if len(a) == 0:
        return {
            "n_users": 0,
            "mean_a": None,
            "mean_b": None,
            "delta": None,
            "ci95": [None, None],
            "p_one_sided": None,
            "p_two_sided": None,
        }

    differences = b - a
    observed = float(differences.mean())
    values, counts = np.unique(differences, return_counts=True)
    rng = np.random.default_rng(seed)
    distribution = np.empty(repeats, dtype=np.float64)
    for start in range(0, repeats, 256):
        stop = min(start + 256, repeats)
        sampled_counts = rng.multinomial(len(a), counts / len(a), size=stop - start)
        distribution[start:stop] = (sampled_counts @ values) / len(a)

    centered = distribution - observed
    ci_low, ci_high = np.quantile(distribution, [0.025, 0.975]).tolist()
    p_one_sided = float((1 + np.count_nonzero(centered >= observed)) / (repeats + 1)) if observed >= 0 else float(
        1.0 - np.count_nonzero(centered <= observed) / (repeats + 1)
    )
    p_two_sided = float((1 + np.count_nonzero(np.abs(centered) >= abs(observed))) / (repeats + 1))
    return {
        "n_users": len(a),
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "delta": observed,
        "ci95": [float(ci_low), float(ci_high)],
        "p_one_sided": min(1.0, max(0.0, p_one_sided)),
        "p_two_sided": min(1.0, max(0.0, p_two_sided)),
    }


def compare_family_holm(
    proposed_user_scores: np.ndarray,
    rival_scores_map: dict[str, np.ndarray],
    mask: np.ndarray | None = None,
    repeats: int = 10_000,
    seed: int = 42,
    max_workers: int | None = None,
) -> list[dict[str, Any]]:
    """Compare proposed model against a family of rivals in parallel across CPU threads + Holm correction."""
    prop = proposed_user_scores if mask is None else proposed_user_scores[mask]
    items = list(rival_scores_map.items())

    def _run_one(entry: tuple[str, np.ndarray]) -> dict[str, Any]:
        rival_name, rival_arr = entry
        riv = rival_arr if mask is None else rival_arr[mask]
        res = paired_bootstrap(riv, prop, repeats=repeats, seed=seed)
        return {"rival": rival_name, **res}

    workers = max_workers or min(len(items), max(1, (os.cpu_count() or 4) // 2))
    if workers > 1 and len(items) > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            raw_rows = list(pool.map(_run_one, items))
    else:
        raw_rows = [_run_one(entry) for entry in items]

    valid_p = [r["p_one_sided"] if r["p_one_sided"] is not None else 1.0 for r in raw_rows]
    adjusted_one = holm_adjust(valid_p) if raw_rows else []
    valid_p2 = [r["p_two_sided"] if r["p_two_sided"] is not None else 1.0 for r in raw_rows]
    adjusted_two = holm_adjust(valid_p2) if raw_rows else []

    for row, p_h1, p_h2 in zip(raw_rows, adjusted_one, adjusted_two):
        row["p_holm_one_sided"] = float(p_h1)
        row["p_holm_two_sided"] = float(p_h2)
    return raw_rows


def evaluate_plan_v2_criteria(
    pefcf_ndcg20: np.ndarray,
    mostpop_ndcg20: np.ndarray,
    ablation3_ndcg20: np.ndarray,
    backbone_ndcg20: np.ndarray,
    eval_user_degrees: np.ndarray,
    repeats: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate pre-registered success criteria (T1), (T2), (T3) used during development:

    - (T1): PEF-CF > MostPop on BOTH n_u == 1 and n_u == 2 with 95% CI > 0.
    - (T2): PEF-CF > Ablation 3 (Backbone + short-history training) on n_u <= 2 with 95% CI > 0.
    - (T3): On n_u > 5, PEF-CF is not statistically significantly worse than Backbone (95% CI upper >= 0).
    """
    mask_n1 = eval_user_degrees == 1
    mask_n2 = eval_user_degrees == 2
    mask_short = (eval_user_degrees >= 1) & (eval_user_degrees <= 2)
    mask_long = eval_user_degrees > 5

    t1_n1 = paired_bootstrap(mostpop_ndcg20[mask_n1], pefcf_ndcg20[mask_n1], repeats=repeats, seed=seed)
    t1_n2 = paired_bootstrap(mostpop_ndcg20[mask_n2], pefcf_ndcg20[mask_n2], repeats=repeats, seed=seed)
    t1_short = paired_bootstrap(mostpop_ndcg20[mask_short], pefcf_ndcg20[mask_short], repeats=repeats, seed=seed)
    t1_passed = bool(
        (t1_n1["ci95"][0] is not None and t1_n1["ci95"][0] > 0.0)
        and (t1_n2["ci95"][0] is not None and t1_n2["ci95"][0] > 0.0)
    )

    t2_short = paired_bootstrap(ablation3_ndcg20[mask_short], pefcf_ndcg20[mask_short], repeats=repeats, seed=seed)
    t2_all = paired_bootstrap(ablation3_ndcg20, pefcf_ndcg20, repeats=repeats, seed=seed)
    t2_passed = bool(t2_short["ci95"][0] is not None and t2_short["ci95"][0] > 0.0)

    t3_long = paired_bootstrap(backbone_ndcg20[mask_long], pefcf_ndcg20[mask_long], repeats=repeats, seed=seed)
    # Not significantly worse at alpha=0.05 means 95% CI of (PEF-CF - Backbone) is not strictly below 0
    t3_passed = bool(t3_long["n_users"] == 0 or (t3_long["ci95"][1] is not None and t3_long["ci95"][1] >= 0.0))

    return {
        "T1_passed": t1_passed,
        "T1_n_u==1": t1_n1,
        "T1_n_u==2": t1_n2,
        "T1_n_u<=2": t1_short,
        "T2_passed": t2_passed,
        "T2_n_u<=2": t2_short,
        "T2_all": t2_all,
        "T3_passed": t3_passed,
        "T3_n_u>5": t3_long,
        "all_criteria_passed": bool(t1_passed and t2_passed and t3_passed),
    }
