"""FastAPI service exposing rubric evaluation, agreement, pairwise, and regression APIs."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .agreement import compute_agreement, compute_pairwise_win_rates, detect_regressions
from .rubric import RubricSpec, TaskEvaluation, evaluate_response

app = FastAPI(title="LLM Evaluation & Rubric-Scoring Harness", version="0.1.0")


class EvaluateRequest(BaseModel):
    spec: RubricSpec
    model_name: str
    response: str


class AgreementRequest(BaseModel):
    rater_a: list[int]
    rater_b: list[int]


class PairwiseRequest(BaseModel):
    model_scores: dict[str, dict[str, float]]


class RegressionRequest(BaseModel):
    baseline_results: dict[str, dict]
    candidate_results: dict[str, dict]
    score_drop_threshold: float = 0.05


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/evaluate", response_model=TaskEvaluation)
def evaluate_endpoint(req: EvaluateRequest) -> TaskEvaluation:
    return evaluate_response(req.spec, req.model_name, req.response)


@app.post("/agreement")
def agreement_endpoint(req: AgreementRequest) -> dict[str, float]:
    try:
        return compute_agreement(req.rater_a, req.rater_b)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/pairwise")
def pairwise_endpoint(req: PairwiseRequest) -> dict[str, dict[str, float]]:
    return compute_pairwise_win_rates(req.model_scores)


@app.post("/regression")
def regression_endpoint(req: RegressionRequest) -> dict[str, object]:
    return detect_regressions(req.baseline_results, req.candidate_results, req.score_drop_threshold)
