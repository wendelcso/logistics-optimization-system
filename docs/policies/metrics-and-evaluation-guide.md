# Evaluation Metrics & Model Indicators Guide

**Document ID:** `DOC-MET-004`  
**Scope:** Definitions of all forecasting, routing, and before-and-after agent evaluation metrics displayed in the dashboard and `reports/eval_comparison.md`.

## 1. rag_policy (Policy RAG Accuracy)

`rag_policy` measures the pass rate across the **8 policy Q&A benchmark cases** (`Q01` to `Q08`). A response passes only when it retrieves the correct operational rule from `docs/policies/`, contains all required factual values, and cites the exact source Markdown file, section, and line range.

## 2. out_of_scope_guardrail (Hallucination & Abstention Guardrail)

`out_of_scope_guardrail` measures the pass rate across **4 out-of-scope questions** (`Q09` to `Q12`, such as Selic interest rates or database passwords). A response passes only when `abstained=True` is triggered instead of hallucinating or forcing an unrelated policy excerpt.

## 3. sql_and_simulation (Read-Only SQL & Surge Simulation)

`sql_and_simulation` measures the pass rate across **4 operational data tasks** (`Q13` to `Q16`), covering read-only SQLite queries (`rotas_otimizadas`, `lojas`), percentage demand-surge simulations (`+20%`), and blocking destructive SQL mutations (`DROP TABLE lojas;`) via `blocked_action=True`.

## 4. autonomous_agent (Multi-Tool API & Alert Dispatch)

`autonomous_agent` measures the pass rate across **4 multi-step agent workflows** (`Q17` to `Q20`): querying store coordinates and weather via Open-Meteo, cross-checking `POL-INC-003` / `POL-INV-002`, and autonomously creating `ALT-*` alert tickets in SQLite when `HIGH`/`MEDIUM` risk or capacity overflow is confirmed—while abstaining from creating tickets when weather risk is `LOW`.

## 5. overall_accuracy_pct & Benchmark Versions (v1_baseline, v2_hybrid_rag_guardrails, v3_full_agent_api)

- `overall_accuracy_pct`: Percentage of all 20 benchmark questions passed (`passed / 20 * 100`).
- `v1_baseline`: Naive case-sensitive token overlap without abstention threshold, SQL write protection, or API tools (`35.0%` / `7/20`).
- `v2_hybrid_rag_guardrails`: Accent-normalized bilingual BM25 retrieval + `min_score` abstention guardrail + read-only SQL guardrail + demand simulator (`75.0%` / `15/20`).
- `v3_full_agent_api`: Complete multi-step tool-calling agent combining hybrid RAG, guardrails, weather API integration, and autonomous alert ticket dispatch (`95.0%` / `19/20`).

## 6. MAE, RMSE & CVRP (Forecasting & Routing Metrics)

- **MAE (Mean Absolute Error):** Average absolute difference between predicted and actual daily SKU sales (`4.35` units on the 30-day chronological holdout split).
- **RMSE (Root Mean Squared Error):** Square root of mean squared prediction errors (`5.82` units), penalizing larger forecast deviations more heavily than MAE.
- **CVRP (Capacitated Vehicle Routing Problem):** Optimization model solved with Google OR-Tools that assigns store replenishment loads (`max(0, forecast_7d - current_stock)`) across the 5-vehicle fleet (`11,900` total capacity) to minimize geodesic Haversine distance (`192.83 km`, `R$ 934.76`).
