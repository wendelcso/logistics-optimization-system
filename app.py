"""Operational Streamlit dashboard for logistics forecasting, CVRP routing, and RAG agent."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List

import folium
import pandas as pd
import plotly.express as px
from sqlalchemy import create_engine
import streamlit as st
from streamlit_folium import st_folium


DB_PATH = Path("data/processed/logistica.db")
EVAL_PATH = Path("reports/eval_results.json")

TEXTS: Dict[str, Dict[str, str]] = {
    "pt": {
        "page_title": "Copiloto de Planejamento Logistico",
        "lang_label": "Idioma / Language",
        "sidebar_info": "Consulte rotas, diagnostique rupturas, simule demanda, cheque clima ao vivo ou pergunte sobre qualquer metrica.",
        "api_header": "Modo do Copiloto",
        "api_key_label": "Chave Gemini opcional (LLM Tool-Calling)",
        "api_key_help": "Opcional. Sem chave, o copiloto executa todas as ferramentas em modo deterministico offline.",
        "mode_llm": "Modo ativo: LLM Tool-Calling (Gemini 3.5 Flash Lite)",
        "mode_offline": "Modo ativo: Agente Deterministico de Ferramentas (Offline)",
        "title": "Copiloto de Planejamento Logistico e Estoque",
        "caption": "Previsao de Demanda (LightGBM) | Roteirizacao CVRP (OR-Tools) | RAG e Agente Autonomo (FastAPI & Open-Meteo)",
        "db_missing": "Banco de dados nao encontrado. Execute: `python -m src.data_generator`, `python -m src.forecasting` e `python -m src.optimizer`.",
        "kpi_stores": "Lojas Atendidas",
        "kpi_demand": "Demanda Prevista (7d)",
        "kpi_distance": "Distancia Total",
        "kpi_cost": "Custo Estimado Frota",
        "map_header": "Mapa de Rotas Otimizadas (RMBH)",
        "chart_header": "Demanda Prevista por Loja e Categoria (7 dias)",
        "chart_x": "Loja",
        "chart_y": "Unidades Previstas",
        "routes_header": "Plano de Rotas da Frota",
        "chat_header": "Copiloto Operacional (RAG, SQL, Clima e Alertas)",
        "quick_actions_label": "Acoes rapidas:",
        "qa_map": "Explicar mapa de rotas",
        "qa_map_prompt": "O que esse mapa de rotas quer dizer?",
        "qa_stock": "Diagnosticar rupturas",
        "qa_stock_prompt": "Quais lojas estao com risco de ruptura hoje?",
        "qa_surge": "Simular demanda +20%",
        "qa_surge_prompt": "Se a demanda prevista subir 20%, qual sera a demanda de reposicao e a utilizacao da frota?",
        "qa_weather": "Clima Pampulha (LJ_02)",
        "qa_weather_prompt": "Verifique o clima na Pampulha (LJ_02) e abra um alerta operacional se houver risco.",
        "qa_alerts": "Alertas abertos",
        "qa_alerts_prompt": "Quais alertas abertos existem no momento?",
        "chat_placeholder": "Pergunte sobre rotas, ruptura de estoque, clima na LJ_02, politicas ou metricas (ex: o que e passed?)...",
        "chat_spinner": "Executando ferramentas, RAG e simulacoes...",
        "chat_error": "Nao foi possivel consultar o agente:",
        "traces_label": "Fontes RAG e Ferramentas Executadas",
        "eval_header": "Benchmark de Avaliacao (Antes vs Depois)",
        "metrics_expander": "Definicoes das Metricas e Versoes",
        "metrics_guide": (
            "- **`version`**: Etapa comparada no benchmark (`v1_baseline`, `v2_hybrid_rag_guardrails`, `v3_full_agent_api`).\n"
            "- **`passed`**: Quantidade de acertos sobre as 20 perguntas (`acertos/20`, subindo de `7/20` para `19/20`).\n"
            "- **`rag_policy`**: Taxa de acerto nas 8 perguntas sobre politicas operacionais (`Q01`-`Q08`), exigindo fatos exatos e citacao de arquivo/secao/linha.\n"
            "- **`out_of_scope_guardrail`**: Taxa de bloqueio seguro em 4 perguntas fora do escopo (`Q09`-`Q12`), exigindo abstencao sem alucinar.\n"
            "- **`sql_and_simulation`**: Taxa de acerto em 4 tarefas de dados (`Q13`-`Q16`), incluindo consultas SQL read-only, simulacao de demanda e bloqueio de `DROP TABLE`.\n"
            "- **`autonomous_agent`**: Taxa de acerto em 4 fluxos multi-etapas (`Q17`-`Q20`), integrando API de clima (Open-Meteo), politicas e abertura autonoma de tickets `ALT-*` apenas quando ha risco real.\n"
            "- **`overall_accuracy_pct`**: Percentual global de acertos nas 20 perguntas (`v1_baseline`: 35.0% -> `v2_hybrid_rag_guardrails`: 75.0% -> `v3_full_agent_api`: 95.0%).\n"
            "- **`MAE` / `RMSE`**: Erro medio absoluto (`4.35` un.) e raiz do erro quadratico medio (`5.82` un.) do LightGBM no split temporal de 30 dias."
        ),
    },
    "en": {
        "page_title": "Logistics Planning & Operations Copilot",
        "lang_label": "Language / Idioma",
        "sidebar_info": "Explain routes, diagnose stockout risks, simulate demand, check live store weather, or ask about benchmark metrics.",
        "api_header": "Copilot Mode",
        "api_key_label": "Optional Gemini Key (LLM Tool-Calling)",
        "api_key_help": "Optional. Without a key, the copilot runs all tools via the deterministic offline engine.",
        "mode_llm": "Active mode: LLM Tool-Calling (Gemini 3.5 Flash Lite)",
        "mode_offline": "Active mode: Deterministic Tool Agent (Offline)",
        "title": "Logistics Planning & Operations Copilot",
        "caption": "Demand Forecasting (LightGBM) | CVRP Routing (OR-Tools) | Grounded RAG & Autonomous Agent (FastAPI & Open-Meteo)",
        "db_missing": "Database not found. Run: `python -m src.data_generator`, `python -m src.forecasting`, and `python -m src.optimizer`.",
        "kpi_stores": "Stores Served",
        "kpi_demand": "7-Day Forecast Demand",
        "kpi_distance": "Total Distance",
        "kpi_cost": "Estimated Fleet Cost",
        "map_header": "Optimized Route Map (RMBH)",
        "chart_header": "7-Day Forecast Demand by Store and Category",
        "chart_x": "Store",
        "chart_y": "Forecast Units",
        "routes_header": "Fleet Routing Plan",
        "chat_header": "Operational Copilot (RAG, SQL, Weather & Alerts)",
        "quick_actions_label": "Quick actions:",
        "qa_map": "Explain route map",
        "qa_map_prompt": "What does this route map mean?",
        "qa_stock": "Diagnose stockouts",
        "qa_stock_prompt": "Which stores have stockout risk today?",
        "qa_surge": "Simulate +20% surge",
        "qa_surge_prompt": "If forecast demand rises 20%, what will replenishment demand and fleet utilization be?",
        "qa_weather": "Weather Pampulha (LJ_02)",
        "qa_weather_prompt": "Check weather in Pampulha (LJ_02) and create an operational alert if there is risk.",
        "qa_alerts": "Open alerts",
        "qa_alerts_prompt": "Which open alerts exist right now?",
        "chat_placeholder": "Ask about routes, stockouts, weather at LJ_02, policies, or metrics (ex: what is passed?)...",
        "chat_spinner": "Running tools, policy RAG, and simulations...",
        "chat_error": "Agent execution failed:",
        "traces_label": "RAG Sources & Executed Tools",
        "eval_header": "Evaluation Benchmark (Before vs After)",
        "metrics_expander": "Metric & Version Definitions",
        "metrics_guide": (
            "- **`version`**: Benchmark stage compared (`v1_baseline`, `v2_hybrid_rag_guardrails`, `v3_full_agent_api`).\n"
            "- **`passed`**: Cases passed out of 20 benchmark questions (`passed/20`, improving from `7/20` to `19/20`).\n"
            "- **`rag_policy`**: Pass rate across 8 operational policy questions (`Q01`-`Q08`), requiring factual accuracy and exact file/section/line citations.\n"
            "- **`out_of_scope_guardrail`**: Pass rate across 4 out-of-scope questions (`Q09`-`Q12`), requiring explicit abstention instead of hallucination.\n"
            "- **`sql_and_simulation`**: Pass rate across 4 data tasks (`Q13`-`Q16`), covering read-only SQL queries, demand surge simulation, and blocking `DROP TABLE` mutations.\n"
            "- **`autonomous_agent`**: Pass rate across 4 multi-tool workflows (`Q17`-`Q20`), combining Open-Meteo weather checks, policy lookup, and autonomous `ALT-*` ticket creation only when actual risk exists.\n"
            "- **`overall_accuracy_pct`**: Overall accuracy across all 20 benchmark cases (`v1_baseline`: 35.0% -> `v2_hybrid_rag_guardrails`: 75.0% -> `v3_full_agent_api`: 95.0%).\n"
            "- **`MAE` / `RMSE`**: Mean Absolute Error (`4.35` units) and Root Mean Squared Error (`5.82` units) of LightGBM on the 30-day chronological holdout split."
        ),
    },
}

st.set_page_config(
    page_title="Logistics Operations Copilot",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    [data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.18);
        border-radius: 6px;
        padding: 0.75rem 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=60)
def load_dashboard_data() -> Dict[str, pd.DataFrame]:
    """Load store, forecast, route, and fleet tables from SQLite."""
    engine = create_engine(f"sqlite:///{DB_PATH}")
    return {
        "lojas": pd.read_sql("SELECT * FROM lojas", engine),
        "previsoes": pd.read_sql("SELECT * FROM previsoes_demanda", engine),
        "rotas": pd.read_sql("SELECT * FROM rotas_otimizadas", engine),
        "frota": pd.read_sql("SELECT * FROM frota", engine),
    }


def build_routes_map(lojas_df: pd.DataFrame, rotas_df: pd.DataFrame) -> folium.Map:
    """Build Folium map with depot, retail stores, and optimized CVRP polylines."""
    cd = lojas_df[lojas_df["tipo"] == "CD"].iloc[0]
    route_map = folium.Map(location=[cd["latitude"], cd["longitude"]], zoom_start=11)

    coords_map = {
        row["id_local"]: (row["latitude"], row["longitude"])
        for _, row in lojas_df.iterrows()
    }

    for _, row in lojas_df.iterrows():
        is_cd = row["tipo"] == "CD"
        folium.Marker(
            location=[row["latitude"], row["longitude"]],
            popup=f"{row['nome']} ({row['id_local']})<br>Stock: {row['estoque_atual']}",
            icon=folium.Icon(color="red" if is_cd else "blue", icon="home" if is_cd else "shopping-cart"),
        ).add_to(route_map)

    colors: List[str] = ["green", "purple", "orange", "darkred", "cadetblue"]
    for idx, route in rotas_df.iterrows():
        nodes = [n.strip() for n in route["sequencia_rota"].split("->")]
        points = [coords_map[n] for n in nodes if n in coords_map]
        folium.PolyLine(
            locations=points,
            color=colors[idx % len(colors)],
            weight=4,
            opacity=0.8,
            tooltip=f"{route['id_veiculo']} ({route['modelo']}) - {route['distancia_km']} km",
        ).add_to(route_map)

    return route_map


def _has_valid_key(val: str) -> bool:
    clean = val.strip()
    return bool(clean and not clean.startswith("sua_chave") and not clean.startswith("your_") and len(clean) >= 16)


def main() -> None:
    """Render the logistics planning and operations copilot interface."""
    lang_choice = st.sidebar.radio(
        "Idioma / Language",
        options=["PT-BR", "EN-US"],
        index=0,
        horizontal=True,
    )
    lang = "pt" if lang_choice == "PT-BR" else "en"
    t = TEXTS[lang]
    st.sidebar.caption(t["sidebar_info"])

    st.sidebar.divider()
    st.sidebar.subheader(t["api_header"])
    env_key = os.getenv("GOOGLE_API_KEY", "")
    user_key = st.sidebar.text_input(
        t["api_key_label"],
        value="",
        type="password",
        help=t["api_key_help"],
    )
    effective_key = user_key.strip() if _has_valid_key(user_key) else (env_key if _has_valid_key(env_key) else "")
    use_llm = bool(effective_key)
    st.sidebar.caption(t["mode_llm"] if use_llm else t["mode_offline"])

    st.title(t["title"])
    st.caption(t["caption"])

    if not DB_PATH.exists():
        st.error(t["db_missing"])
        return

    data = load_dashboard_data()
    lojas_df = data["lojas"]
    previsoes_df = data["previsoes"]
    rotas_df = data["rotas"]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric(t["kpi_stores"], int((lojas_df["tipo"] == "Loja").sum()))
    col2.metric(t["kpi_demand"], f"{int(previsoes_df['demanda_prevista'].sum()):,}")
    col3.metric(t["kpi_distance"], f"{rotas_df['distancia_km'].sum():.1f} km")
    col4.metric(t["kpi_cost"], f"R$ {rotas_df['custo_estimado_brl'].sum():,.2f}")

    st.divider()

    left_col, right_col = st.columns([1.1, 1])

    with left_col:
        st.subheader(t["map_header"])
        route_map = build_routes_map(lojas_df, rotas_df)
        st_folium(route_map, width=None, height=420)

    with right_col:
        st.subheader(t["chart_header"])
        agg_df = (
            previsoes_df.groupby(["id_local", "categoria"], as_index=False)["demanda_prevista"]
            .sum()
        )
        fig = px.bar(
            agg_df,
            x="id_local",
            y="demanda_prevista",
            color="categoria",
            barmode="stack",
            labels={"id_local": t["chart_x"], "demanda_prevista": t["chart_y"]},
        )
        fig.update_layout(height=420, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig, use_container_width=True)

    st.subheader(t["routes_header"])
    st.dataframe(rotas_df, use_container_width=True, hide_index=True)

    st.divider()

    st.subheader(t["chat_header"])
    st.caption(t["quick_actions_label"])
    qa_cols = st.columns(5)
    quick_prompt = None
    qa_buttons = [
        ("qa_map", "qa_map_prompt"),
        ("qa_stock", "qa_stock_prompt"),
        ("qa_surge", "qa_surge_prompt"),
        ("qa_weather", "qa_weather_prompt"),
        ("qa_alerts", "qa_alerts_prompt"),
    ]
    for col, (lbl_key, prm_key) in zip(qa_cols, qa_buttons):
        if col.button(t[lbl_key], use_container_width=True):
            quick_prompt = t[prm_key]

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("traces"):
                with st.expander(t["traces_label"]):
                    for trace in msg["traces"]:
                        st.write(
                            f"- `{trace['tool_name']}` ({trace['status']}, {trace['latency_ms']} ms): "
                            f"{trace['output_summary']}"
                        )

    typed_prompt = st.chat_input(t["chat_placeholder"])
    prompt = quick_prompt or typed_prompt
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner(t["chat_spinner"]):
                traces_payload = []
                try:
                    from src.ai_agent import LogisticsCopilotAgent

                    agent = LogisticsCopilotAgent()
                    res = agent.run(
                        prompt,
                        mode="v3_full_agent_api",
                        lang=lang,
                        use_llm=use_llm,
                        api_key=effective_key or None,
                        provider="gemini",
                    )
                    answer = res.answer
                    traces_payload = [
                        {
                            "tool_name": tr.tool_name,
                            "status": tr.status,
                            "latency_ms": tr.latency_ms,
                            "output_summary": tr.output_summary,
                        }
                        for tr in res.tool_calls
                    ]
                except Exception as exc:
                    answer = f"{t['chat_error']} {exc}"
                st.markdown(answer)
                if traces_payload:
                    with st.expander(t["traces_label"]):
                        for trace in traces_payload:
                            st.write(
                                f"- `{trace['tool_name']}` ({trace['status']}, {trace['latency_ms']} ms): "
                                f"{trace['output_summary']}"
                            )
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "traces": traces_payload}
                )

    if EVAL_PATH.exists():
        st.divider()
        st.subheader(t["eval_header"])
        eval_data = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
        summary_df = pd.DataFrame(eval_data.get("summary", []))
        if not summary_df.empty:
            st.dataframe(summary_df, use_container_width=True, hide_index=True)
        with st.expander(t["metrics_expander"]):
            st.markdown(t["metrics_guide"])


if __name__ == "__main__":
    main()
