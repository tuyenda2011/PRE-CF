"""Full-catalog evaluation, history-length stratification, metrics, and paired bootstrap statistics."""
from src.evaluation.evaluator import (
    EVALUATION_PROTOCOL,
    STRATA_DEFINITIONS,
    Evaluator,
    evaluate_stratified_predictions,
)
from src.evaluation.metrics import (
    compute_coverage_and_gini,
    compute_mean_log_popularity_array,
    compute_mostpop_overlap_arrays,
    compute_topk_metrics,
    per_user_ranking_arrays,
)
from src.evaluation.statistics import (
    compare_family_holm,
    holm_adjust,
    paired_bootstrap,
)

__all__ = [
    "EVALUATION_PROTOCOL",
    "STRATA_DEFINITIONS",
    "Evaluator",
    "compare_family_holm",
    "compute_coverage_and_gini",
    "compute_mean_log_popularity_array",
    "compute_mostpop_overlap_arrays",
    "compute_topk_metrics",
    "evaluate_stratified_predictions",
    "holm_adjust",
    "paired_bootstrap",
    "per_user_ranking_arrays",
]
