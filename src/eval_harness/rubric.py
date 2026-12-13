"""Deterministic rubric evaluation engine for LLM text, JSON, and Python outputs."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from typing import Any, Optional

from pydantic import BaseModel, Field


class RubricSpec(BaseModel):
    """Structured evaluation criteria for a single prompt/task."""

    task_id: str
    category: str = "instruction"
    require_json: bool = False
    required_keys: list[str] = Field(default_factory=list)
    required_patterns: list[str] = Field(default_factory=list)
    forbidden_patterns: list[str] = Field(default_factory=list)
    max_words: Optional[int] = None
    min_words: Optional[int] = None
    python_fn_name: Optional[str] = None
    unit_tests: list[dict[str, Any]] = Field(default_factory=list)
    edge_tests: list[dict[str, Any]] = Field(default_factory=list)
    weights: dict[str, float] = Field(
        default_factory=lambda: {
            "instruction_following": 0.35,
            "accuracy": 0.40,
            "edge_cases": 0.25,
        }
    )


class CriterionScore(BaseModel):
    """Score and diagnostic details for one rubric criterion."""

    name: str
    score: float
    passed: bool
    notes: str


class TaskEvaluation(BaseModel):
    """Complete evaluation outcome for one model output on a task."""

    task_id: str
    model_name: str
    overall_score: float
    passed: bool
    failure_tags: list[str] = Field(default_factory=list)
    criteria: dict[str, CriterionScore]


def _run_python_cases(code: str, fn_name: str, cases: list[dict[str, Any]]) -> tuple[int, list[str]]:
    if not cases:
        return 0, []
    runner = f"""
import json, sys
ns = {{}}
src = sys.stdin.read()
exec(compile(src, "<model_output>", "exec"), ns)
fn = ns[{fn_name!r}]
cases = json.loads({json.dumps(json.dumps(cases))})
ok = 0
errs = []
for idx, c in enumerate(cases):
    try:
        out = fn(*c.get("args", []), **c.get("kwargs", {{}}))
        if out == c["expected"]:
            ok += 1
        else:
            errs.append(f"case_{{idx}}:expected={{c['expected']!r}},got={{out!r}}")
    except Exception as exc:
        errs.append(f"case_{{idx}}:{{type(exc).__name__}}:{{exc}}")
print(json.dumps({{"ok": ok, "errs": errs}}))
"""
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", runner],
            input=code,
            text=True,
            capture_output=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode != 0:
            err = proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else "runtime_error"
            return 0, [err]
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        return int(payload["ok"]), list(payload["errs"])
    except subprocess.TimeoutExpired:
        return 0, ["timeout"]
    except Exception as exc:
        return 0, [str(exc)]


def evaluate_response(spec: RubricSpec, model_name: str, response: str) -> TaskEvaluation:
    """Evaluate a model output deterministically against a RubricSpec."""
    failure_tags: list[str] = []

    # 1) Instruction-following checks (JSON validity, required keys, word bounds, regex rules)
    inst_checks_total = 0
    inst_checks_passed = 0
    inst_notes: list[str] = []

    if spec.require_json:
        inst_checks_total += 1
        try:
            parsed = json.loads(response)
            if isinstance(parsed, dict):
                inst_checks_passed += 1
                for key in spec.required_keys:
                    inst_checks_total += 1
                    if key in parsed:
                        inst_checks_passed += 1
                    else:
                        failure_tags.append(f"missing_json_key:{key}")
                        inst_notes.append(f"Missing key '{key}'")
            else:
                failure_tags.append("json_not_object")
                inst_notes.append("JSON root is not an object")
        except json.JSONDecodeError:
            failure_tags.append("invalid_json")
            inst_notes.append("Invalid JSON output")
            inst_checks_total += len(spec.required_keys)

    word_count = len(response.split())
    if spec.max_words is not None:
        inst_checks_total += 1
        if word_count <= spec.max_words:
            inst_checks_passed += 1
        else:
            failure_tags.append("exceeds_max_words")
            inst_notes.append(f"Word count {word_count} > {spec.max_words}")

    if spec.min_words is not None:
        inst_checks_total += 1
        if word_count >= spec.min_words:
            inst_checks_passed += 1
        else:
            failure_tags.append("below_min_words")
            inst_notes.append(f"Word count {word_count} < {spec.min_words}")

    for pat in spec.forbidden_patterns:
        inst_checks_total += 1
        if not re.search(pat, response, flags=re.IGNORECASE):
            inst_checks_passed += 1
        else:
            failure_tags.append("forbidden_pattern")
            inst_notes.append(f"Matched forbidden pattern '{pat}'")

    if inst_checks_total == 0:
        inst_score = 1.0
    else:
        inst_score = inst_checks_passed / inst_checks_total

    # 2) Core accuracy checks (unit tests or required patterns)
    if spec.python_fn_name and spec.unit_tests:
        ok_u, errs_u = _run_python_cases(response, spec.python_fn_name, spec.unit_tests)
        acc_score = ok_u / len(spec.unit_tests)
        if errs_u:
            failure_tags.append("unit_test_failure")
        acc_notes = "; ".join(errs_u) if errs_u else f"{ok_u}/{len(spec.unit_tests)} unit tests passed"
    elif spec.required_patterns:
        matched = sum(1 for pat in spec.required_patterns if re.search(pat, response, flags=re.IGNORECASE))
        acc_score = matched / len(spec.required_patterns)
        if matched < len(spec.required_patterns):
            failure_tags.append("missing_required_content")
        acc_notes = f"{matched}/{len(spec.required_patterns)} required patterns matched"
    else:
        acc_score = 1.0 if response.strip() else 0.0
        acc_notes = "Non-empty response" if acc_score == 1.0 else "Empty response"

    # 3) Edge-case checks
    if spec.python_fn_name and spec.edge_tests:
        ok_e, errs_e = _run_python_cases(response, spec.python_fn_name, spec.edge_tests)
        edge_score = ok_e / len(spec.edge_tests)
        if errs_e:
            failure_tags.append("edge_case_failure")
        edge_notes = "; ".join(errs_e) if errs_e else f"{ok_e}/{len(spec.edge_tests)} edge cases passed"
    else:
        edge_score = 1.0 if (inst_score == 1.0 and acc_score == 1.0) else 0.0
        edge_notes = "No separate edge-case suite; mirrors primary pass"

    w = spec.weights
    overall = round(
        w.get("instruction_following", 0.35) * inst_score
        + w.get("accuracy", 0.40) * acc_score
        + w.get("edge_cases", 0.25) * edge_score,
        4,
    )

    criteria = {
        "instruction_following": CriterionScore(
            name="instruction_following",
            score=round(inst_score, 4),
            passed=inst_score == 1.0,
            notes="; ".join(inst_notes) if inst_notes else "All format constraints satisfied",
        ),
        "accuracy": CriterionScore(
            name="accuracy",
            score=round(acc_score, 4),
            passed=acc_score == 1.0,
            notes=acc_notes,
        ),
        "edge_cases": CriterionScore(
            name="edge_cases",
            score=round(edge_score, 4),
            passed=edge_score == 1.0,
            notes=edge_notes,
        ),
    }

    return TaskEvaluation(
        task_id=spec.task_id,
        model_name=model_name,
        overall_score=overall,
        passed=(inst_score == 1.0 and acc_score == 1.0 and edge_score == 1.0),
        failure_tags=sorted(set(failure_tags)),
        criteria=criteria,
    )
