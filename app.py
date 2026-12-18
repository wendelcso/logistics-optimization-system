"""Dashboard interativo em Streamlit para o Copiloto de Planejamento Logístico e Estoque."""

import json
from pathlib import Path
from typing import Dict, List
import folium
import pandas as pd
import plotly.express as px
from sqlalchemy import create_engine
import streamlit as st
from streamlit_folium import st_folium


DB_PATH = Path("data/processed/logistica.db")

st.set_page_config(
    page_title="Copiloto Logístico & Estoque",
    page_icon="🚚",
    layout="wide",
)


@st.cache_data(ttl=60)
def load_dashboard_data() -> Dict[str, pd.DataFrame]:
    """Carrega as tabelas do SQLite para exibição no dashboard."""
    engine = create_engine(f"sqlite:///{DB_PATH}")
    return {
        "lojas": pd.read_sql("SELECT * FROM lojas", engine),
        "previsoes": pd.read_sql("SELECT * FROM previsoes_demanda", engine),
        "rotas": pd.read_sql("SELECT * FROM rotas_otimizadas", engine),
        "frota": pd.read_sql("SELECT * FROM frota", engine),
    }


def build_routes_map(lojas_df: pd.DataFrame, rotas_df: pd.DataFrame) -> folium.Map:
    """Cria o mapa Folium com o CD, as lojas e as linhas das rotas otimizadas."""
    cd = lojas_df[lojas_df["tipo"] == "CD"].iloc[0]
    m = folium.Map(location=[cd["latitude"], cd["longitude"]], zoom_start=11)

    coords_map = {
        row["id_local"]: (row["latitude"], row["longitude"])
        for _, row in lojas_df.iterrows()
    }

    for _, row in lojas_df.iterrows():
        is_cd = row["tipo"] == "CD"
        folium.Marker(
            location=[row["latitude"], row["longitude"]],
            popup=f"{row['nome']} ({row['id_local']})<br>Estoque: {row['estoque_atual']}",
            icon=folium.Icon(color="red" if is_cd else "blue", icon="home" if is_cd else "shopping-cart"),
        ).add_to(m)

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
        ).add_to(m)

    return m


def main() -> None:
    """Renderiza a interface principal do Copiloto Logístico."""
    st.title("🚚 Copiloto de Planejamento Logístico e Estoque")
    st.caption("Previsão de Demanda (LightGBM) • Otimização de Rotas (OR-Tools) • RAG + Agente Autônomo (FastAPI & Open-Meteo)")

    if not DB_PATH.exists():
        st.error("Banco de dados não encontrado. Execute primeiro: `python -m src.data_generator`, `python -m src.forecasting` e `python -m src.optimizer`.")
        return

    data = load_dashboard_data()
    lojas_df = data["lojas"]
    previsoes_df = data["previsoes"]
    rotas_df = data["rotas"]

    # KPIs principais
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Lojas Atendidas", int((lojas_df["tipo"] == "Loja").sum()))
    col2.metric("Demanda Prevista (7d)", f"{int(previsoes_df['demanda_prevista'].sum()):,} un.")
    col3.metric("Distância Total", f"{rotas_df['distancia_km'].sum():.1f} km")
    col4.metric("Custo Estimado Frota", f"R$ {rotas_df['custo_estimado_brl'].sum():,.2f}")

    st.divider()

    # Mapa e Gráfico lado a lado
    left_col, right_col = st.columns([1.1, 1])

    with left_col:
        st.subheader("🗺️ Mapa de Rotas Otimizadas (BH e Região)")
        route_map = build_routes_map(lojas_df, rotas_df)
        st_folium(route_map, width=None, height=420)

    with right_col:
        st.subheader("📈 Demanda Prevista por Loja e Categoria (7 dias)")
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
            labels={"id_local": "Loja", "demanda_prevista": "Unidades Previstas"},
        )
        fig.update_layout(height=420, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("📋 Plano de Rotas da Frota")
    st.dataframe(rotas_df, use_container_width=True, hide_index=True)

    st.divider()

    # Chat com o Copiloto de IA
    st.subheader("🤖 Copiloto de IA (RAG, SQL, Clima & Alertas Autônomos)")
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("traces"):
                with st.expander("Fontes RAG & Ferramentas Executadas"):
                    for trace in msg["traces"]:
                        st.write(f"- `{trace['tool_name']}` ({trace['status']}, {trace['latency_ms']} ms): {trace['output_summary']}")

    if prompt := st.chat_input("Ex: Verifique o clima na Pampulha (LJ_02) e abra alerta se houver risco; ou qual a restrição na Savassi?"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Executando ferramentas, RAG e simulações..."):
                traces_payload = []
                try:
                    from src.ai_agent import LogisticsCopilotAgent

                    agent = LogisticsCopilotAgent()
                    res = agent.run(prompt, mode="v3_full_agent_api")
                    answer = res.answer
                    traces_payload = [
                        {
                            "tool_name": t.tool_name,
                            "status": t.status,
                            "latency_ms": t.latency_ms,
                            "output_summary": t.output_summary,
                        }
                        for t in res.tool_calls
                    ]
                except Exception as exc:
                    answer = f"⚠️ Não foi possível consultar o agente: {exc}"
                st.markdown(answer)
                if traces_payload:
                    with st.expander("Fontes RAG & Ferramentas Executadas"):
                        for trace in traces_payload:
                            st.write(f"- `{trace['tool_name']}` ({trace['status']}, {trace['latency_ms']} ms): {trace['output_summary']}")
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "traces": traces_payload}
                )

    eval_path = Path("reports/eval_results.json")
    if eval_path.exists():
        st.divider()
        st.subheader("📊 Benchmark de Avaliação (Antes vs Depois)")
        eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
        summary_df = pd.DataFrame(eval_data.get("summary", []))
        if not summary_df.empty:
            st.dataframe(summary_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
