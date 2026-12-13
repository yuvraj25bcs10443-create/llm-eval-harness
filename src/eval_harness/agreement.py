"""Inter-rater agreement (Cohen's Kappa), pairwise ranking, and regression triage."""

from __future__ import annotations

from collections import defaultdict
from typing import Sequence

from sklearn.metrics import cohen_kappa_score, f1_score


def compute_agreement(rater_a: Sequence[int], rater_b: Sequence[int]) -> dict[str, float]:
    """Compute Cohen's Kappa, raw percent agreement, and macro-F1 between two raters."""
    if len(rater_a) != len(rater_b) or not rater_a:
        raise ValueError("Rater label sequences must be non-empty and equal length.")

    raw_agree = sum(a == b for a, b in zip(rater_a, rater_b)) / len(rater_a)
    # Handle degenerate all-identical constant vectors safely
    if len(set(rater_a)) == 1 and len(set(rater_b)) == 1 and set(rater_a) == set(rater_b):
        kappa = 1.0
    else:
        kappa = float(cohen_kappa_score(rater_a, rater_b))

    macro_f1 = float(f1_score(rater_a, rater_b, average="macro", zero_division=0))
    return {
        "n_items": len(rater_a),
        "raw_agreement": round(raw_agree, 4),
        "cohens_kappa": round(kappa, 4),
        "macro_f1": round(macro_f1, 4),
    }


def compute_pairwise_win_rates(
    model_scores: dict[str, dict[str, float]],
    tie_eps: float = 1e-6,
) -> dict[str, dict[str, float]]:
    """Compute head-to-head pairwise win rates (ties count as 0.5) across shared tasks."""
    models = sorted(model_scores.keys())
    stats: dict[str, dict[str, float]] = {}

    for m in models:
        wins = 0.0
        losses = 0.0
        ties = 0.0
        comparisons = 0
        for other in models:
            if m == other:
                continue
            shared_tasks = set(model_scores[m].keys()) & set(model_scores[other].keys())
            for tid in shared_tasks:
                comparisons += 1
                diff = model_scores[m][tid] - model_scores[other][tid]
                if diff > tie_eps:
                    wins += 1.0
                elif diff < -tie_eps:
                    losses += 1.0
                else:
                    ties += 1.0
        win_rate = (wins + 0.5 * ties) / comparisons if comparisons else 0.0
        stats[m] = {
            "comparisons": comparisons,
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "win_rate": round(win_rate, 4),
        }
    return stats


def detect_regressions(
    baseline_results: dict[str, dict],
    candidate_results: dict[str, dict],
    score_drop_threshold: float = 0.05,
) -> dict[str, object]:
    """Compare baseline vs. candidate evaluation runs and classify regressions vs. improvements."""
    regressions = []
    improvements = []
    unchanged = 0

    for tid in sorted(set(baseline_results.keys()) & set(candidate_results.keys())):
        base = baseline_results[tid]
        cand = candidate_results[tid]
        delta = round(cand["overall_score"] - base["overall_score"], 4)

        if (base["passed"] and not cand["passed"]) or delta <= -score_drop_threshold:
            regressions.append({
                "task_id": tid,
                "baseline_score": base["overall_score"],
                "candidate_score": cand["overall_score"],
                "delta": delta,
                "new_failure_tags": sorted(set(cand.get("failure_tags", [])) - set(base.get("failure_tags", []))),
            })
        elif (not base["passed"] and cand["passed"]) or delta >= score_drop_threshold:
            improvements.append({
                "task_id": tid,
                "baseline_score": base["overall_score"],
                "candidate_score": cand["candidate_score"] if "candidate_score" in cand else cand["overall_score"],
                "delta": delta,
            })
        else:
            unchanged += 1

    tag_counts: dict[str, int] = defaultdict(int)
    for reg in regressions:
        for tag in reg["new_failure_tags"]:
            tag_counts[tag] += 1

    return {
        "total_compared": len(set(baseline_results.keys()) & set(candidate_results.keys())),
        "regression_count": len(regressions),
        "improvement_count": len(improvements),
        "unchanged_count": unchanged,
        "regression_failure_breakdown": dict(tag_counts),
        "regressions": regressions,
    }
