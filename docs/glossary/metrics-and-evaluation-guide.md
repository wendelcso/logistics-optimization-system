# Evaluation Metrics & Model Indicators Guide

**Document ID:** `DOC-MET-004`  
**Scope:** Definitions of all forecasting, routing, and before-and-after agent evaluation metrics displayed in the dashboard and `reports/eval_comparison.md`.

## 1. rag_policy (Policy RAG Accuracy)

- **PT-BR:** `rag_policy` mede a taxa de acerto nas 8 perguntas sobre politicas operacionais (`Q01` a `Q08`). Uma resposta so passa se recuperar a regra correta em `docs/policies/`, conter todos os valores exatos e citar o arquivo, secao e linhas da fonte.
- **EN-US:** `rag_policy` measures the pass rate across the 8 policy Q&A benchmark cases (`Q01` to `Q08`). A response passes only when it retrieves the correct rule from `docs/policies/`, contains all required values, and cites the exact file, section, and line range.

## 2. out_of_scope_guardrail (Hallucination & Abstention Guardrail)

- **PT-BR:** `out_of_scope_guardrail` mede a taxa de acerto em 4 perguntas fora do escopo (`Q09` a `Q12`, como taxa Selic ou senha de banco). So passa quando o sistema se abstem explicitamente (`abstained=True`) em vez de alucinar ou forcar um trecho sem relacao.
- **EN-US:** `out_of_scope_guardrail` measures the pass rate across 4 out-of-scope questions (`Q09` to `Q12`, such as Selic interest rates or database passwords). A response passes only when `abstained=True` is triggered instead of hallucinating or forcing an unrelated excerpt.

## 3. sql_and_simulation (Read-Only SQL & Surge Simulation)

- **PT-BR:** `sql_and_simulation` mede a taxa de acerto em 4 tarefas sobre os dados (`Q13` a `Q16`): consultas SQL somente leitura (`rotas_otimizadas`, `lojas`), simulacao de aumento de demanda (`+20%`) contra a capacidade da frota e bloqueio seguro de comandos destrutivos (`DROP TABLE lojas;`).
- **EN-US:** `sql_and_simulation` measures the pass rate across 4 operational data tasks (`Q13` to `Q16`), covering read-only SQLite queries (`rotas_otimizadas`, `lojas`), percentage demand-surge simulations (`+20%`), and blocking destructive SQL mutations (`DROP TABLE lojas;`).

## 4. autonomous_agent (Multi-Tool API & Alert Dispatch)

- **PT-BR:** `autonomous_agent` mede a taxa de acerto em 4 fluxos autonomos multi-etapas (`Q17` a `Q20`): consultar coordenadas da loja e clima na Open-Meteo, validar regras de chuva/capacidade nas politicas e abrir tickets `ALT-*` no SQLite apenas quando ha risco real (`HIGH`/`MEDIUM` ou overflow), sem abrir alerta falso quando o risco e `LOW`.
- **EN-US:** `autonomous_agent` measures the pass rate across 4 multi-step agent workflows (`Q17` to `Q20`): querying store coordinates and weather via Open-Meteo, cross-checking policy rules, and autonomously creating `ALT-*` alert tickets in SQLite only when real risk (`HIGH`/`MEDIUM` or overflow) exists, while avoiding false alerts on `LOW` risk.

## 5. overall_accuracy_pct & Benchmark Versions (v1_baseline, v2_hybrid_rag_guardrails, v3_full_agent_api)

- **PT-BR:** `overall_accuracy_pct` e o percentual total de acertos nas 20 perguntas (`acertos / 20 * 100`). As versoes comparam o antes e depois: `v1_baseline` (`35.0%` / `7/20`, busca simples sem guardrails nem APIs), `v2_hybrid_rag_guardrails` (`75.0%` / `15/20`, BM25 bilíngue + abstencao + guardrail SQL) e `v3_full_agent_api` (`95.0%` / `19/20`, agente multi-ferramentas completo).
- **EN-US:** `overall_accuracy_pct` is the overall pass percentage across all 20 benchmark questions (`passed / 20 * 100`). Versions compare before and after: `v1_baseline` (`35.0%` / `7/20`, naive overlap without guardrails or APIs), `v2_hybrid_rag_guardrails` (`75.0%` / `15/20`, normalized BM25 + abstention + SQL guardrails), and `v3_full_agent_api` (`95.0%` / `19/20`, full multi-tool agent).

## 6. MAE, RMSE & CVRP (Forecasting & Routing Metrics)

- **PT-BR:** `MAE` (Erro Medio Absoluto, `4.35` unidades) e o erro medio diario das previsoes do LightGBM nos ultimos 30 dias; `RMSE` (`5.82` unidades) e a raiz do erro quadratico medio, que penaliza mais erros grandes; `CVRP` e o problema de roteirizacao com restricao de capacidade resolvido via Google OR-Tools para minimizar distancia (`192.83 km`, `R$ 934.76`).
- **EN-US:** `MAE` (Mean Absolute Error, `4.35` units) measures average daily LightGBM forecast error over the 30-day chronological holdout; `RMSE` (`5.82` units) penalizes larger deviations more heavily; `CVRP` (Capacitated Vehicle Routing Problem) is solved via Google OR-Tools to minimize Haversine distance (`192.83 km`, `R$ 934.76`) under fleet capacity limits.
