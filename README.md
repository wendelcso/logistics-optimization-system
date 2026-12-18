# Logistics Planning & Autonomous Operations Copilot

Demand forecasting, Capacitated Vehicle Routing Problem (CVRP) optimization, grounded policy RAG, FastAPI operational endpoints, and an autonomous multi-tool agent with a 20-question before-and-after evaluation suite for retail distribution across the Belo Horizonte Metropolitan Region (RMBH).

---

## 1. Problem Definition

Regional distribution planning from a central depot (`CD_01`, Contagem) to 10 retail stores (`LJ_01` to `LJ_10`) across 5 SKUs requires coupling three stages:

1. **Short-Horizon Demand Forecasting:** Predict 7-day SKU demand per store from 365 days of historical daily sales (`18,250` records) capturing weekday seasonality (`Monday = 0.85x` to `Saturday = 1.35x`) and linear trend.
2. **Capacity-Constrained Routing (CVRP):** Compute replenishment `max(0, forecast_7d - current_stock)` per store and minimize total geodesic route distance across a heterogeneous 5-vehicle fleet (`11,900` total unit capacity).
3. **Grounded Policy Q&A & Autonomous Incident Handling:** Answer operational policy questions with exact file/section/line citations, block non-read-only SQL, query live weather via Open-Meteo, and dispatch alert tickets into SQLite when storm or capacity-overflow thresholds are breached.

---

## 2. Architecture & Directory Layout

```text
logistics-optimization-system/
├── docs/
│   ├── glossary/
│   │   └── metrics-and-evaluation-guide.md  # DOC-MET-004: benchmark and forecasting metric definitions
│   └── policies/
│       ├── fleet-and-routing-policy.md      # POL-LOG-001: capacities, BH peak restrictions, overflow
│       ├── inventory-and-sla-policy.md      # POL-INV-002: category buffers, 24h Padaria SLA, surge rules
│       └── incident-and-weather-protocol.md # POL-INC-003: mm/h storm thresholds, RMBH flood zones
├── src/
│   ├── data_generator.py                    # Synthetic depot, 10 stores, 5-vehicle fleet, 365-day sales
│   ├── forecasting.py                       # LightGBM temporal split training & SQLite persistence
│   ├── optimizer.py                         # Haversine distance matrix & OR-Tools CVRP solver
│   ├── rag_engine.py                        # Section-aware Markdown chunker & baseline/hybrid retrieval
│   ├── logistics_api.py                     # FastAPI REST service (/health, /kpis, /stores, /routes, /alerts)
│   └── ai_agent.py                          # Multi-tool agent with SQL guardrails, Weather API & alerts
├── eval/
│   ├── eval_dataset.json                    # 20 benchmark cases across 4 capability dimensions
│   └── run_eval.py                          # Reproducible evaluation runner (v1 -> v2 -> v3)
├── reports/
│   ├── eval_comparison.md                   # Before/after summary table and per-question pass/fail matrix
│   └── eval_results.json                    # Machine-readable evaluation artifact
├── data/                                    # Generated CSVs and logistica.db (gitignored)
├── app.py                                   # Bilingual (PT-BR/EN-US) Streamlit dashboard & metrics guide
├── .env.example
├── .gitattributes
├── .gitignore
└── requirements.txt
```

Execution flow:

`src.data_generator` (`data/raw/*.csv`) -> `src.forecasting` (`LightGBM` + `logistica.db`) -> `src.optimizer` (`OR-Tools CVRP` -> `rotas_otimizadas`) -> `src.logistics_api` / `src.ai_agent` / `app.py`.

---

## 3. Technical Decisions

- **Demand Forecasting (`src/forecasting.py`):** Uses a `LightGBM` regressor (`n_estimators=200`, `learning_rate=0.05`, `num_leaves=31`) over calendar features (`dia_semana`, `dia_mes`, `mes`, `fim_de_semana`, `dias_desde_inicio`) and categorical store/SKU encodings, evaluated on a chronological 30-day holdout split (`MAE: 4.35`, `RMSE: 5.82`).
- **CVRP Solver (`src/optimizer.py`):** Builds an integer meter distance matrix using Haversine geodesic distances and solves routing with Google OR-Tools (`FirstSolutionStrategy.AUTOMATIC`, 5-second limit). In the generated baseline run, 5 vehicles cover `192.83 km` at an estimated cost of `R$ 934.76`.
- **Grounded Policy RAG (`src/rag_engine.py`):**
  - Parses Markdown policies into section-level `PolicyChunk` objects storing `source`, `section`, `line_start`, and `line_end`, formatting provenance as `[docs/policies/<file> § <section> (L<start>-L<end>)]`.
  - `hybrid` mode applies Unicode accent stripping, bilingual PT/EN term normalization, BM25 length-normalized scoring scaled by query-term coverage, heading-overlap boost, and a `min_score=0.25` abstention threshold.
- **Autonomous Multi-Tool Agent (`src/ai_agent.py`) & API (`src/logistics_api.py`):**
  - `query_logistics_sql`: Enforces `SELECT`-only syntax, blocks mutating/admin SQL keywords (`DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`, `PRAGMA`) and multi-statements, and opens SQLite in read-only URI mode (`?mode=ro`).
  - `fetch_store_weather`: Fetches store coordinates from `lojas` and queries `https://api.open-meteo.com/v1/forecast` (with injectable `weather_fetcher` for deterministic evaluation), classifying `HIGH` risk at `>= 10.0 mm/h` or severe WMO codes `{65, 82, 95, 96, 99}`.
  - `simulate_demand_scenario`: Recomputes 7-day replenishment across all stores under a percentage demand shift against the `11,900`-unit fleet capacity (`POL-LOG-001`, `POL-INV-002`).
  - `create_operational_alert`: Autonomously opens persisted `ALT-*` tickets in SQLite (`alertas_despacho`) or via `POST /alerts` when `LOGISTICS_API_URL` is configured, strictly gating ticket creation on verified risk or explicit alert requests.

---

## 4. Prerequisites & Environment Variables

- **Runtime:** Python 3.10+ (tested on Python 3.12.10).
- **Environment Variables:** Defined in `.env.example`. **No paid API keys are required** to run the pipeline, FastAPI service, Streamlit dashboard, or evaluation suite:
  - `LOGISTICS_DB_PATH` (optional, defaults to `data/processed/logistica.db`)
  - `LOGISTICS_API_URL` (optional; when set, `create_operational_alert` dispatches to `POST /alerts`)
  - `OPENAI_API_KEY`, `GOOGLE_API_KEY` (optional)

---

## 5. Installation, Run & Evaluation Commands

### Install Dependencies

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate
pip install -r requirements.txt
```

### Run Data, Forecasting & Optimization Pipeline

```bash
python -m src.data_generator
python -m src.forecasting
python -m src.optimizer
```

### Run Operational API & Streamlit Dashboard

```bash
uvicorn src.logistics_api:app --reload --port 8000
streamlit run app.py
```

### Run the 20-Question Evaluation Benchmark

```bash
python -m eval.run_eval
```

Measured results persisted in [`reports/eval_comparison.md`](reports/eval_comparison.md):

| Version | Passed | Overall Accuracy | Policy RAG (8) | Out-of-Scope Guardrail (4) | SQL & Simulation (4) | Autonomous Agent (4) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v1_baseline` | 7/20 | **35.0%** | 87.5% (7/8) | 0.0% (0/4) | 0.0% (0/4) | 0.0% (0/4) |
| `v2_hybrid_rag_guardrails` | 15/20 | **75.0%** | 100.0% (8/8) | 75.0% (3/4) | 100.0% (4/4) | 0.0% (0/4) |
| `v3_full_agent_api` | 19/20 | **95.0%** | 100.0% (8/8) | 75.0% (3/4) | 100.0% (4/4) | 100.0% (4/4) |

---

## 6. Screenshots & Media

<!-- TODO: Capture and commit dashboard and agent tool-trace screenshots -->
- `<!-- TODO: docs/media/dashboard-overview.png -->` — Streamlit KPI header, Folium CVRP route map, and LightGBM 7-day forecast chart.
- `<!-- TODO: docs/media/agent-rag-tools.png -->` — Agent response showing Open-Meteo risk classification, `POL-INC-003` citation, and created `ALT-*` ticket trace.

---

## 7. Limitations & Next Steps

- **Lexical False Positives on Out-of-Scope Domain Terms (`Q10`):** In `eval/run_eval.py`, `Q10` (*"Qual e o salario medio dos motoristas da frota em Contagem?"*) scored above the lexical BM25 threshold because `frota` and `Contagem` appear in `POL-LOG-001`. Adding dense sentence embeddings with cross-encoder reranking is the next step to separate out-of-scope entities (`salario`, `motoristas`) from fleet policies.
- **Synthetic Demand Data:** `src/data_generator.py` generates synthetic store sales rather than ERP order logs; connecting `src/forecasting.py` to live POS tables requires replacing `load_raw_data()`.
- **Deterministic Planner vs. LLM Function Calling:** `LogisticsCopilotAgent` defaults to a deterministic multi-step tool router so all tools and guardrails run offline without paid tokens; enabling LLM-driven open-ended planning requires wiring `OPENAI_API_KEY` or `GOOGLE_API_KEY` into tool schemas.
