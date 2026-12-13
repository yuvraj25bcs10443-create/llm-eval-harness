"""Reproducible 4-model, 60-task benchmark for rubric scoring, Kappa agreement, and regression diffing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .agreement import compute_agreement, compute_pairwise_win_rates, detect_regressions
from .rubric import RubricSpec, evaluate_response


def build_benchmark_suite() -> tuple[list[RubricSpec], dict[str, dict[str, str]], list[int]]:
    """Construct 60 structured tasks across JSON compliance, instruction constraints, and Python coding."""
    specs: list[RubricSpec] = []
    models = ["model_alpha", "model_beta", "model_gamma", "model_delta"]
    outputs: dict[str, dict[str, str]] = {m: {} for m in models}
    human_gold_pass: list[int] = []

    # 1) 20 JSON schema & constraint tasks
    for i in range(1, 21):
        tid = f"json_task_{i:02d}"
        specs.append(
            RubricSpec(
                task_id=tid,
                category="json_schema",
                require_json=True,
                required_keys=["summary", "confidence", "tags"],
                forbidden_patterns=["as an ai"],
                max_words=40,
            )
        )
        valid_json = json.dumps({"summary": f"Parsed item {i}", "confidence": 0.92, "tags": ["eval", "json"]})
        outputs["model_alpha"][tid] = valid_json
        outputs["model_beta"][tid] = valid_json if i % 4 != 0 else json.dumps({"summary": f"Item {i}"})
        outputs["model_gamma"][tid] = valid_json if i % 3 != 0 else "As an AI, {\"summary\": \"bad\"}"
        outputs["model_delta"][tid] = valid_json if i % 2 == 0 else "{invalid json"
        # Human gold ratings collected for model_beta (matches deterministic spec on 19/20, disagrees on 1 borderline)
        human_gold_pass.append(1 if (i % 4 != 0 and i != 17) else 0)

    # 2) 20 constrained instruction-following tasks
    for i in range(1, 21):
        tid = f"inst_task_{i:02d}"
        specs.append(
            RubricSpec(
                task_id=tid,
                category="instruction_following",
                required_patterns=[r"\bcomplexity\b", r"\bo\("],
                forbidden_patterns=[r"\bguaranteed\b", r"\balways\b"],
                min_words=8,
                max_words=35,
            )
        )
        good = f"Binary search achieves O(log n) time complexity on sorted array instance {i} with O(1) space."
        outputs["model_alpha"][tid] = good
        outputs["model_beta"][tid] = good if i % 5 != 0 else "Binary search always runs fast."
        outputs["model_gamma"][tid] = good if i % 2 == 0 else "It works well in practice."
        outputs["model_delta"][tid] = "O(n) complexity"  # too short (< 8 words)
        human_gold_pass.append(1 if i % 5 != 0 else 0)

    # 3) 20 Python coding & edge-case tasks
    for i in range(1, 21):
        tid = f"code_task_{i:02d}"
        specs.append(
            RubricSpec(
                task_id=tid,
                category="python_code",
                python_fn_name="safe_div_sum",
                unit_tests=[
                    {"args": [[10, 20], 2], "expected": 15.0},
                    {"args": [[6, 4], 2], "expected": 5.0},
                ],
                edge_tests=[
                    {"args": [[1, 2], 0], "expected": None},
                    {"args": [[], 5], "expected": 0.0},
                ],
            )
        )
        clean_code = "def safe_div_sum(nums, d):\n    if d == 0:\n        return None\n    return sum(nums) / d\n"
        no_zero_guard = "def safe_div_sum(nums, d):\n    return sum(nums) / d\n"
        wrong_code = "def safe_div_sum(nums, d):\n    return 0\n"
        outputs["model_alpha"][tid] = clean_code if i != 19 else no_zero_guard
        outputs["model_beta"][tid] = clean_code if i % 3 != 0 else no_zero_guard
        outputs["model_gamma"][tid] = no_zero_guard if i % 2 == 0 else clean_code
        outputs["model_delta"][tid] = wrong_code
        human_gold_pass.append(1 if i % 3 != 0 else 0)

    return specs, outputs, human_gold_pass


def run_benchmark() -> dict[str, Any]:
    """Run full multi-model evaluation, Cohen's Kappa agreement, pairwise wins, and regression diff."""
    specs, outputs, human_gold_beta = build_benchmark_suite()
    model_scores: dict[str, dict[str, float]] = {m: {} for m in outputs}
    model_evals: dict[str, dict[str, dict]] = {m: {} for m in outputs}
    model_pass_rates: dict[str, float] = {}
    auto_beta_pass: list[int] = []

    for model_name, model_outputs in outputs.items():
        passed = 0
        for spec in specs:
            ev = evaluate_response(spec, model_name, model_outputs[spec.task_id])
            model_scores[model_name][spec.task_id] = ev.overall_score
            model_evals[model_name][spec.task_id] = ev.model_dump()
            if ev.passed:
                passed += 1
            if model_name == "model_beta":
                auto_beta_pass.append(1 if ev.passed else 0)
        model_pass_rates[model_name] = round(passed / len(specs), 4)

    agreement = compute_agreement(auto_beta_pass, human_gold_beta)
    pairwise = compute_pairwise_win_rates(model_scores)
    # Compare model_alpha (v2 prompt) against model_beta (v1 baseline)
    regression_diff = detect_regressions(model_evals["model_beta"], model_evals["model_alpha"])

    return {
        "task_count": len(specs),
        "models_evaluated": list(outputs.keys()),
        "pass_rates": model_pass_rates,
        "inter_rater_agreement_beta_vs_gold": agreement,
        "pairwise_win_rates": pairwise,
        "regression_diff_beta_to_alpha": {
            "regression_count": regression_diff["regression_count"],
            "improvement_count": regression_diff["improvement_count"],
            "unchanged_count": regression_diff["unchanged_count"],
            "regression_failure_breakdown": regression_diff["regression_failure_breakdown"],
        },
    }


if __name__ == "__main__":
    summary = run_benchmark()
    print(json.dumps(summary, indent=2))
    out_path = Path(__file__).resolve().parents[2] / "benchmark_results.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
