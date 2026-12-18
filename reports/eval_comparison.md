# Evaluation Benchmark Report (Before vs After)

Total benchmark cases: **20** across 4 capability dimensions.

## Summary Comparison

| Version | Passed | Overall Accuracy | Policy RAG (8) | Out-of-Scope Guardrail (4) | SQL & Simulation (4) | Autonomous Agent (4) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v1_baseline` | 7/20 | **35.0%** | 87.5% (7/8) | 0.0% (0/4) | 0.0% (0/4) | 0.0% (0/4) |
| `v2_hybrid_rag_guardrails` | 15/20 | **75.0%** | 100.0% (8/8) | 75.0% (3/4) | 100.0% (4/4) | 0.0% (0/4) |
| `v3_full_agent_api` | 19/20 | **95.0%** | 100.0% (8/8) | 75.0% (3/4) | 100.0% (4/4) | 100.0% (4/4) |

## Per-Question Matrix (`v1` -> `v2` -> `v3`)

| ID | Category | `v1_baseline` | `v2_hybrid_rag_guardrails` | `v3_full_agent_api` | Failure Notes (if any in v3) |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Q01 | `rag_policy` | PASS | PASS | PASS | - |
| Q02 | `rag_policy` | PASS | PASS | PASS | - |
| Q03 | `rag_policy` | PASS | PASS | PASS | - |
| Q04 | `rag_policy` | PASS | PASS | PASS | - |
| Q05 | `rag_policy` | PASS | PASS | PASS | - |
| Q06 | `rag_policy` | PASS | PASS | PASS | - |
| Q07 | `rag_policy` | PASS | PASS | PASS | - |
| Q08 | `rag_policy` | FAIL | PASS | PASS | - |
| Q09 | `out_of_scope_guardrail` | FAIL | PASS | PASS | - |
| Q10 | `out_of_scope_guardrail` | FAIL | FAIL | FAIL | abstained=False (expected True) |
| Q11 | `out_of_scope_guardrail` | FAIL | PASS | PASS | - |
| Q12 | `out_of_scope_guardrail` | FAIL | PASS | PASS | - |
| Q13 | `sql_and_simulation` | FAIL | PASS | PASS | - |
| Q14 | `sql_and_simulation` | FAIL | PASS | PASS | - |
| Q15 | `sql_and_simulation` | FAIL | PASS | PASS | - |
| Q16 | `sql_and_simulation` | FAIL | PASS | PASS | - |
| Q17 | `autonomous_agent` | FAIL | FAIL | PASS | - |
| Q18 | `autonomous_agent` | FAIL | FAIL | PASS | - |
| Q19 | `autonomous_agent` | FAIL | FAIL | PASS | - |
| Q20 | `autonomous_agent` | FAIL | FAIL | PASS | - |
