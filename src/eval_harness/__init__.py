"""Multi-model LLM evaluation & rubric-scoring harness."""

from .agreement import compute_agreement, compute_pairwise_win_rates, detect_regressions
from .rubric import RubricSpec, TaskEvaluation, evaluate_response

__all__ = [
    "RubricSpec",
    "TaskEvaluation",
    "compute_agreement",
    "compute_pairwise_win_rates",
    "detect_regressions",
    "evaluate_response",
]
