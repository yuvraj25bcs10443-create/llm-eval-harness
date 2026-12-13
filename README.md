# Multi-Model LLM Evaluation & Rubric-Scoring Harness

Evaluation framework and FastAPI service for scoring LLM outputs across deterministic JSON/constraint rubrics, isolated Python unit & edge-case tests, pairwise preference win rates, Cohen's $\kappa$ inter-rater reliability, and prompt-regression diffing.

## Features
- **Declarative Multi-Criteria Rubrics (`Pydantic`):** Scores `instruction_following`, `accuracy`, and `edge_cases` with weighted aggregation and structured failure tags.
- **Inter-Rater Reliability (`Scikit-learn`):** Computes `cohen_kappa_score`, raw percent agreement, macro-F1, and head-to-head pairwise win-rate matrices.
- **FastAPI Evaluation Service:** Exposes `/health`, `/evaluate`, `/agreement`, `/pairwise`, and `/regression` endpoints.
- **4-Model, 60-Task Benchmark:** Reproducible benchmark across JSON schema compliance, constrained instruction following, and edge-case Python coding.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -v
PYTHONPATH=src python -m eval_harness.run_eval
uvicorn eval_harness.api:app --app-dir src --reload
```
