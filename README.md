# Multi-Model LLM Evaluation & Rubric-Scoring Harness

![CI](https://github.com/yuvraj25bcs10443-create/llm-eval-harness/actions/workflows/ci.yml/badge.svg)

Evaluation framework and FastAPI service for scoring LLM outputs across deterministic JSON/constraint rubrics, isolated Python unit & edge-case tests, pairwise win-rate matrices, Cohen's $\kappa$ inter-rater reliability, and prompt-regression diffing.

## Verified Benchmark (`4` Model Profiles across `60` Tasks)
| Metric | Result |
| :--- | :--- |
| Model Pass Rates | `0.9833` (alpha), `0.75` (beta), `0.5667` (gamma), `0.1667` (delta) |
| Inter-Rater Reliability vs. Gold | Cohen's $\kappa$ = `0.9565`, Macro-F1 = `0.9783`, Raw = `0.9833` |
| Pairwise Win Rates | `0.7472` (alpha) vs `0.5917` (beta) vs `0.4611` (gamma) vs `0.20` (delta) |
| Regression Triage (`beta` $\rightarrow$ `alpha`) | `1` edge-case regression isolated, `15` improvements, `44` unchanged |

## Quickstart
```bash
pip install -r requirements.txt
pytest -v
PYTHONPATH=src python -m eval_harness.run_eval
uvicorn eval_harness.api:app --app-dir src --reload
```
