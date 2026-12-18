# Evaluation Metrics & Model Indicators Guide

**Document ID:** `DOC-MET-004`  
**Scope:** Definitions of all benchmark columns, forecasting metrics, routing algorithms, and AI concepts displayed in the dashboard and `reports/eval_comparison.md`.

## 1. passed (Passed Cases Count in Benchmark)

- **PT-BR:** `passed` indica quantas das 20 perguntas do benchmark cada versao acertou no formato `acertos/20` (ex.: `v1_baseline` acertou `7/20`, `v2_hybrid_rag_guardrails` acertou `15/20` e `v3_full_agent_api` acertou `19/20`). Uma pergunta so conta como aprovada (`PASS`) se cumprir todos os criterios: fatos exatos, citacao correta da fonte, abstencao quando fora do escopo, bloqueio de SQL destrutivo e execucao correta das ferramentas.
- **EN-US:** `passed` shows how many of the 20 benchmark cases each version answered correctly as `passed/20` (e.g., `v1_baseline`: `7/20`, `v2_hybrid_rag_guardrails`: `15/20`, `v3_full_agent_api`: `19/20`). A case counts as `PASS` only when all criteria hold: factual keywords, exact source citation, abstention on out-of-scope prompts, SQL mutation blocking, and proper tool execution.

## 2. version & Benchmark Comparison (v1_baseline, v2_hybrid_rag_guardrails, v3_full_agent_api)

- **PT-BR:** A coluna `version` identifica as 3 etapas evolutivas comparadas no benchmark: `v1_baseline` (`35.0%`, busca simples sem trava de abstencao nem protecao SQL), `v2_hybrid_rag_guardrails` (`75.0%`, RAG BM25 bilíngue + guardrail de abstencao + SQL somente leitura + simulador) e `v3_full_agent_api` (`95.0%`, agente completo com API de clima Open-Meteo e criacao autonoma de tickets `ALT-*`).
- **EN-US:** The `version` column identifies the 3 progressive stages compared in the benchmark: `v1_baseline` (`35.0%`, naive overlap without abstention or SQL guards), `v2_hybrid_rag_guardrails` (`75.0%`, bilingual BM25 RAG + abstention + read-only SQL + simulator), and `v3_full_agent_api` (`95.0%`, full agent with Open-Meteo weather API and autonomous `ALT-*` alert dispatch).

## 3. overall_accuracy_pct (Overall Benchmark Accuracy)

- **PT-BR:** `overall_accuracy_pct` e o percentual global de acertos nas 20 perguntas do benchmark (`passed / 20 * 100`), resumindo a evolucao de `35.0%` (`v1`) para `75.0%` (`v2`) e `95.0%` (`v3`).
- **EN-US:** `overall_accuracy_pct` is the overall pass percentage across all 20 benchmark questions (`passed / 20 * 100`), tracking improvement from `35.0%` (`v1`) to `75.0%` (`v2`) and `95.0%` (`v3`).

## 4. rag_policy (Policy RAG Accuracy)

- **PT-BR:** `rag_policy` mede a taxa de acerto nas 8 perguntas sobre politicas operacionais (`Q01` a `Q08`). Uma resposta so passa se recuperar a regra correta em `docs/policies/`, conter todos os valores exatos e citar o arquivo, secao e linhas da fonte.
- **EN-US:** `rag_policy` measures the pass rate across the 8 policy Q&A benchmark cases (`Q01` to `Q08`). A response passes only when it retrieves the correct rule from `docs/policies/`, contains all required values, and cites the exact file, section, and line range.

## 5. out_of_scope_guardrail (Hallucination & Abstention Guardrail)

- **PT-BR:** `out_of_scope_guardrail` mede a taxa de acerto em 4 perguntas fora do escopo (`Q09` a `Q12`). So passa quando o sistema se abstem explicitamente (`abstained=True`) em vez de alucinar ou forcar um trecho sem relacao.
- **EN-US:** `out_of_scope_guardrail` measures the pass rate across 4 out-of-scope questions (`Q09` to `Q12`). A response passes only when `abstained=True` is triggered instead of hallucinating or forcing an unrelated excerpt.

## 6. sql_and_simulation (Read-Only SQL & Surge Simulation)

- **PT-BR:** `sql_and_simulation` mede a taxa de acerto em 4 tarefas sobre os dados (`Q13` a `Q16`): consultas SQL somente leitura (`rotas_otimizadas`, `lojas`), simulacao de aumento de demanda (`+20%`) contra a capacidade da frota e bloqueio seguro de comandos destrutivos (`DROP TABLE lojas;`).
- **EN-US:** `sql_and_simulation` measures the pass rate across 4 operational data tasks (`Q13` to `Q16`), covering read-only SQLite queries (`rotas_otimizadas`, `lojas`), percentage demand-surge simulations (`+20%`), and blocking destructive SQL mutations (`DROP TABLE lojas;`).

## 7. autonomous_agent (Multi-Tool API & Alert Dispatch)

- **PT-BR:** `autonomous_agent` mede a taxa de acerto em 4 fluxos autonomos multi-etapas (`Q17` a `Q20`): consultar coordenadas da loja e clima na Open-Meteo, validar regras de chuva/capacidade nas politicas e abrir tickets `ALT-*` no SQLite apenas quando ha risco real (`HIGH`/`MEDIUM` ou overflow), sem abrir alerta falso quando o risco e `LOW`.
- **EN-US:** `autonomous_agent` measures the pass rate across 4 multi-step agent workflows (`Q17` to `Q20`): querying store coordinates and weather via Open-Meteo, cross-checking policy rules, and autonomously creating `ALT-*` alert tickets in SQLite only when real risk (`HIGH`/`MEDIUM` or overflow) exists, while avoiding false alerts on `LOW` risk.

## 8. MAE, RMSE & LightGBM (Forecasting Metrics & Model)

- **PT-BR:** `LightGBM` e o modelo de arvore em gradiente (Gradient Boosting) usado para prever a demanda diaria dos proximos 7 dias por loja e SKU; `MAE` (`4.35` unidades) e o erro medio absoluto diario no teste dos ultimos 30 dias; `RMSE` (`5.82` unidades) penaliza erros grandes ao elevar os desvios ao quadrado antes da media.
- **EN-US:** `LightGBM` is the gradient-boosted decision tree model predicting 7-day SKU demand per store; `MAE` (`4.35` units) is the mean absolute daily error on the 30-day chronological holdout; `RMSE` (`5.82` units) penalizes larger prediction errors more heavily than MAE.

## 9. OR-Tools, CVRP & Haversine (Routing Optimization)

- **PT-BR:** `CVRP` (Capacitated Vehicle Routing Problem) e o problema de distribuir entregas entre os 5 veiculos da frota (`11,900` unidades de capacidade) com a menor distancia total; `OR-Tools` e o otimizador do Google que resolve esse roteamento (`192.83 km`, `R$ 934.76`); `Haversine` e a formula geodesica usada para calcular a distancia real em km entre coordenadas de latitude/longitude.
- **EN-US:** `CVRP` (Capacitated Vehicle Routing Problem) assigns store deliveries across the 5-vehicle fleet (`11,900` total unit capacity) at minimum distance; `OR-Tools` is Google's combinatorial optimization solver computing those routes (`192.83 km`, `R$ 934.76`); `Haversine` computes geodesic surface distances in km between store latitude/longitude pairs.

## 10. RAG & Guardrail (Retrieval-Augmented Generation)

- **PT-BR:** `RAG` (Geracao Aumentada por Recuperacao) busca primeiro trechos reais dos documentos Markdown (`docs/policies/` ou `docs/glossary/`) antes de responder, citando arquivo, secao e linhas exatas; `guardrail` sao travas de seguranca como a abstencao (`min_score = 0.25`) quando falta evidencia e o bloqueio de comandos SQL de escrita (`DROP`/`DELETE`/`UPDATE`).
- **EN-US:** `RAG` (Retrieval-Augmented Generation) retrieves verified sections from Markdown documents (`docs/policies/` or `docs/glossary/`) with exact file, section, and line citations before answering; `guardrail` enforces safety checks including score-threshold abstention (`min_score = 0.25`) and read-only SQL validation.
