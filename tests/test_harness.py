"""Tests for rubric scoring, agreement analytics, regression diffing, and FastAPI routes."""

from fastapi.testclient import TestClient

from eval_harness.agreement import compute_agreement, detect_regressions
from eval_harness.api import app
from eval_harness.rubric import RubricSpec, evaluate_response
from eval_harness.run_eval import run_benchmark

client = TestClient(app)


def test_rubric_evaluates_json_and_code_deterministically():
    spec = RubricSpec(
        task_id="t1",
        require_json=True,
        required_keys=["answer", "rationale"],
        max_words=25,
    )
    ok = evaluate_response(spec, "m1", '{"answer": 42, "rationale": "Verified algebraically"}')
    assert ok.passed is True
    assert ok.overall_score == 1.0

    bad = evaluate_response(spec, "m1", '{"answer": 42}')
    assert bad.passed is False
    assert "missing_json_key:rationale" in bad.failure_tags


def test_agreement_and_regression_detection():
    agr = compute_agreement([1, 1, 0, 1, 0, 0], [1, 1, 0, 0, 0, 0])
    assert agr["n_items"] == 6
    assert 0.5 < agr["cohens_kappa"] < 1.0

    base = {"t1": {"overall_score": 1.0, "passed": True, "failure_tags": []}}
    cand = {"t1": {"overall_score": 0.4, "passed": False, "failure_tags": ["edge_case_failure"]}}
    diff = detect_regressions(base, cand)
    assert diff["regression_count"] == 1
    assert diff["regression_failure_breakdown"] == {"edge_case_failure": 1}


def test_fastapi_endpoints():
    assert client.get("/health").json() == {"status": "ok"}

    eval_resp = client.post(
        "/evaluate",
        json={
            "spec": {
                "task_id": "code1",
                "python_fn_name": "add",
                "unit_tests": [{"args": [2, 3], "expected": 5}],
                "edge_tests": [{"args": [-1, 1], "expected": 0}],
            },
            "model_name": "alpha",
            "response": "def add(a, b):\n    return a + b\n",
        },
    )
    assert eval_resp.status_code == 200
    assert eval_resp.json()["passed"] is True

    agr_resp = client.post("/agreement", json={"rater_a": [1, 0, 1, 1], "rater_b": [1, 0, 1, 1]})
    assert agr_resp.status_code == 200
    assert agr_resp.json()["cohens_kappa"] == 1.0


def test_full_4_model_60_task_benchmark():
    metrics = run_benchmark()
    assert metrics["task_count"] == 60
    assert len(metrics["models_evaluated"]) == 4
    assert metrics["inter_rater_agreement_beta_vs_gold"]["cohens_kappa"] > 0.9
