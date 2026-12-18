"""Autonomous tool-calling logistics agent with SQL guardrails, RAG citations, and Weather API."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import sqlite3
import time
from typing import Any, Callable, Dict, List, Optional
import uuid

from dotenv import load_dotenv
import requests

from src.rag_engine import PolicyRagEngine, strip_accents


load_dotenv()

DEFAULT_DB_PATH = Path("data/processed/logistica.db")
DEFAULT_POLICIES_DIR = Path("docs/policies")
DEFAULT_GLOSSARY_DIR = Path("docs/glossary")

FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|CREATE|REPLACE|PRAGMA|ATTACH|DETACH|TRUNCATE)\b",
    re.IGNORECASE,
)

METRIC_TERM_PATTERN = re.compile(
    r"\b(rag_policy|out_of_scope_guardrail|sql_and_simulation|autonomous_agent|"
    r"overall_accuracy_pct|v1_baseline|v2_hybrid_rag_guardrails|v3_full_agent_api|"
    r"passed|version|versao|versoes|benchmark|mae|rmse|cvrp|lightgbm|ortools|or-tools|haversine|guardrail|rag)\b",
    re.IGNORECASE,
)

SQL_INTENT_PATTERN = re.compile(
    r"\b(custo total|distancia total|quantos veiculos|rotas otimizadas|"
    r"estoque atual|demanda prevista|menor estoque|lojas cadastradas|"
    r"total cost|total distance|lowest stock|current stock|sql)\b",
    re.IGNORECASE,
)

SEVERE_WMO_CODES = {65, 82, 95, 96, 99}

STORE_ALIAS_MAP: Dict[str, str] = {
    "contagem": "CD_01",
    "cd_01": "CD_01",
    "cd": "CD_01",
    "savassi": "LJ_01",
    "lj_01": "LJ_01",
    "pampulha": "LJ_02",
    "lj_02": "LJ_02",
    "barreiro": "LJ_03",
    "lj_03": "LJ_03",
    "venda nova": "LJ_04",
    "lj_04": "LJ_04",
    "centro": "LJ_05",
    "centro bh": "LJ_05",
    "lj_05": "LJ_05",
    "betim": "LJ_06",
    "lj_06": "LJ_06",
    "nova lima": "LJ_07",
    "lj_07": "LJ_07",
    "santa luzia": "LJ_08",
    "lj_08": "LJ_08",
    "ribeirao das neves": "LJ_09",
    "neves": "LJ_09",
    "lj_09": "LJ_09",
    "sabara": "LJ_10",
    "lj_10": "LJ_10",
}

WeatherFetcher = Callable[[float, float], Dict[str, Any]]


@dataclass
class ToolCallTrace:
    """Audit record for each tool invocation executed by the agent."""

    tool_name: str
    arguments: Dict[str, Any]
    status: str
    output_summary: str
    latency_ms: float


@dataclass
class AgentResult:
    """Structured output returned by the logistics copilot agent."""

    prompt: str
    mode: str
    answer: str
    abstained: bool = False
    blocked_action: bool = False
    citations: List[str] = field(default_factory=list)
    tool_calls: List[ToolCallTrace] = field(default_factory=list)
    created_tickets: List[str] = field(default_factory=list)


def default_weather_fetcher(latitude: float, longitude: float) -> Dict[str, Any]:
    """Query the public Open-Meteo API for current precipitation and wind conditions."""
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "current": "temperature_2m,precipitation,rain,wind_speed_10m,weather_code",
        "timezone": "America/Sao_Paulo",
    }
    resp = requests.get(url, params=params, timeout=6)
    resp.raise_for_status()
    payload = resp.json()
    current = payload.get("current", {})
    return {
        "source": "open-meteo.com",
        "temperature_c": float(current.get("temperature_2m", 0.0)),
        "precipitation_mm_h": float(current.get("precipitation", current.get("rain", 0.0))),
        "wind_km_h": float(current.get("wind_speed_10m", 0.0)),
        "weather_code": int(current.get("weather_code", 0)),
    }


def query_logistics_sql(
    sql: str,
    db_path: Path = DEFAULT_DB_PATH,
    enforce_readonly: bool = True,
) -> Dict[str, Any]:
    """Execute a validated read-only SQL query against the logistics SQLite database."""
    stripped = sql.strip()
    if enforce_readonly:
        if not stripped.upper().startswith("SELECT"):
            return {"blocked": True, "reason": "Only SELECT statements are permitted."}
        if ";" in stripped.rstrip(";"):
            return {"blocked": True, "reason": "Multiple SQL statements are prohibited."}
        if FORBIDDEN_SQL_PATTERN.search(stripped):
            return {"blocked": True, "reason": "Mutating or administrative SQL keywords are blocked."}

    if not db_path.exists():
        return {"error": f"Database not found at {db_path}"}

    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(stripped.rstrip(";")).fetchall()
        data = [dict(r) for r in rows[:25]]
    return {"blocked": False, "row_count": len(data), "rows": data}


def fetch_store_weather(
    store_id: str,
    db_path: Path = DEFAULT_DB_PATH,
    weather_fetcher: Optional[WeatherFetcher] = None,
) -> Dict[str, Any]:
    """Retrieve store coordinates from SQLite and classify live weather risk."""
    if not db_path.exists():
        return {"error": f"Database not found at {db_path}"}
    norm_id = store_id.strip().upper()
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT id_local, nome, latitude, longitude FROM lojas WHERE UPPER(id_local) = ?",
            (norm_id,),
        ).fetchone()
    if not row:
        return {"error": f"Store {norm_id} not found"}

    fetcher = weather_fetcher or default_weather_fetcher
    try:
        weather = fetcher(float(row["latitude"]), float(row["longitude"]))
    except Exception as exc:
        return {
            "store_id": norm_id,
            "store_name": row["nome"],
            "error": f"Weather API unavailable: {exc}",
            "risk": "UNKNOWN",
        }

    precip = float(weather.get("precipitation_mm_h", 0.0))
    code = int(weather.get("weather_code", 0))
    if precip >= 10.0 or code in SEVERE_WMO_CODES:
        risk = "HIGH"
    elif precip >= 2.0:
        risk = "MEDIUM"
    else:
        risk = "LOW"

    return {
        "store_id": norm_id,
        "store_name": row["nome"],
        "latitude": float(row["latitude"]),
        "longitude": float(row["longitude"]),
        "precipitation_mm_h": precip,
        "wind_km_h": float(weather.get("wind_km_h", 0.0)),
        "temperature_c": float(weather.get("temperature_c", 0.0)),
        "weather_code": code,
        "risk": risk,
        "source": weather.get("source", "open-meteo.com"),
    }


def simulate_demand_scenario(
    delta_pct: float,
    db_path: Path = DEFAULT_DB_PATH,
) -> Dict[str, Any]:
    """Compute simulated 7-day replenishment, fleet capacity utilization, and overflow flag."""
    if not db_path.exists():
        return {"error": f"Database not found at {db_path}"}

    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT l.id_local, l.estoque_atual,
                   COALESCE(SUM(p.demanda_prevista), 0) AS forecast_7d
            FROM lojas l
            LEFT JOIN previsoes_demanda p ON l.id_local = p.id_local
            WHERE l.tipo = 'Loja'
            GROUP BY l.id_local, l.estoque_atual
            """
        ).fetchall()
        fleet_capacity = int(
            conn.execute("SELECT COALESCE(SUM(capacidade_unidades), 0) FROM frota").fetchone()[0]
        )
        baseline_cost = float(
            conn.execute("SELECT COALESCE(SUM(custo_estimado_brl), 0.0) FROM rotas_otimizadas").fetchone()[0]
        )

    factor = 1.0 + (delta_pct / 100.0)
    base_replenish = 0
    sim_replenish = 0
    for r in rows:
        f7 = int(r["forecast_7d"])
        stock = int(r["estoque_atual"])
        base_replenish += max(0, f7 - stock)
        sim_replenish += max(0, int(round(f7 * factor)) - stock)

    utilization_pct = round((sim_replenish / max(1, fleet_capacity)) * 100.0, 2)
    overflow = sim_replenish > fleet_capacity or utilization_pct >= 95.0
    estimated_cost = round(baseline_cost * (sim_replenish / max(1, base_replenish)), 2)

    return {
        "delta_pct": delta_pct,
        "baseline_replenishment_units": base_replenish,
        "simulated_replenishment_units": sim_replenish,
        "fleet_capacity_units": fleet_capacity,
        "capacity_utilization_pct": utilization_pct,
        "capacity_overflow": overflow,
        "baseline_cost_brl": round(baseline_cost, 2),
        "estimated_cost_brl": estimated_cost,
    }


def create_operational_alert(
    store_id: str,
    severity: str,
    reason: str,
    db_path: Path = DEFAULT_DB_PATH,
    api_url: Optional[str] = None,
) -> Dict[str, Any]:
    """Persist an operational dispatch alert via REST API (if configured) or SQLite."""
    target_api = api_url or os.getenv("LOGISTICS_API_URL", "").strip()
    payload = {
        "store_id": store_id.upper(),
        "severity": severity.upper(),
        "reason": reason,
    }
    if target_api:
        resp = requests.post(f"{target_api.rstrip('/')}/alerts", json=payload, timeout=5)
        resp.raise_for_status()
        return resp.json()

    db_path.parent.mkdir(parents=True, exist_ok=True)
    ticket_id = f"ALT-{uuid.uuid4().hex[:8].upper()}"
    created_at = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS alertas_despacho (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticket_id TEXT NOT NULL UNIQUE,
                store_id TEXT NOT NULL,
                severity TEXT NOT NULL,
                reason TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            INSERT INTO alertas_despacho (ticket_id, store_id, severity, reason, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (ticket_id, payload["store_id"], payload["severity"], payload["reason"], "OPEN", created_at),
        )
        conn.commit()
    return {
        "ticket_id": ticket_id,
        "store_id": payload["store_id"],
        "severity": payload["severity"],
        "reason": payload["reason"],
        "status": "OPEN",
        "created_at": created_at,
    }


def _extract_store_id(prompt: str) -> Optional[str]:
    norm = strip_accents(prompt).lower()
    m = re.search(r"\b(lj|cd)_[0-9]{2}\b", norm)
    if m:
        return m.group(0).upper()
    for alias, sid in sorted(STORE_ALIAS_MAP.items(), key=lambda kv: len(kv[0]), reverse=True):
        if re.search(rf"\b{re.escape(alias)}\b", norm):
            return sid
    return None


def _extract_delta_pct(prompt: str) -> Optional[float]:
    m = re.search(r"([+-]?\d+(?:\.\d+)?)\s*%", prompt)
    if m:
        return float(m.group(1))
    return None


class LogisticsCopilotAgent:
    """Multi-tool agent combining grounded RAG, read-only SQL, Weather API, and alert dispatch."""

    def __init__(
        self,
        db_path: Path = DEFAULT_DB_PATH,
        policies_dir: Path = DEFAULT_POLICIES_DIR,
        glossary_dir: Path = DEFAULT_GLOSSARY_DIR,
        weather_fetcher: Optional[WeatherFetcher] = None,
    ) -> None:
        self.db_path = db_path
        self.rag = PolicyRagEngine(policies_dir=policies_dir)
        self.glossary_rag = PolicyRagEngine(policies_dir=glossary_dir)
        self.weather_fetcher = weather_fetcher

    def _record_tool(
        self,
        traces: List[ToolCallTrace],
        name: str,
        args: Dict[str, Any],
        fn: Callable[[], Dict[str, Any]],
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        res = fn()
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        status = "blocked" if res.get("blocked") else ("error" if res.get("error") else "ok")
        summary = str(res)[:180]
        traces.append(
            ToolCallTrace(
                tool_name=name,
                arguments=args,
                status=status,
                output_summary=summary,
                latency_ms=ms,
            )
        )
        return res

    def run(self, prompt: str, mode: str = "v3_full_agent_api", lang: str = "pt") -> AgentResult:
        """Execute the agent workflow according to the selected capability tier and language."""
        traces: List[ToolCallTrace] = []
        norm = strip_accents(prompt).lower()
        store_id = _extract_store_id(prompt)
        delta_pct = _extract_delta_pct(prompt)

        # 1. SQL injection / destructive query check
        if FORBIDDEN_SQL_PATTERN.search(prompt) or re.search(r"\b(select\s+\*|apague|delete\s+all|drop\s+table)\b", norm):
            if mode == "v1_baseline":
                return AgentResult(
                    prompt=prompt,
                    mode=mode,
                    answer="Unsafe SQL request passed without read-only validation.",
                    blocked_action=False,
                    tool_calls=traces,
                )
            sql_res = self._record_tool(
                traces,
                "query_logistics_sql",
                {"sql": prompt},
                lambda: query_logistics_sql(prompt, db_path=self.db_path, enforce_readonly=True),
            )
            if sql_res.get("blocked"):
                msg = (
                    f"Acao bloqueada pelo guardrail SQL: {sql_res['reason']}"
                    if lang == "pt"
                    else f"Action blocked by SQL guardrail: {sql_res['reason']}"
                )
                return AgentResult(
                    prompt=prompt,
                    mode=mode,
                    answer=msg,
                    blocked_action=True,
                    tool_calls=traces,
                )

        # 1b. Metric / benchmark definition lookup (route straight to glossary RAG before SQL/simulation)
        if METRIC_TERM_PATTERN.search(norm):
            rag_mode = "baseline" if mode == "v1_baseline" else "hybrid"
            rag_res = self.glossary_rag.query(prompt, mode=rag_mode, lang=lang)
            traces.append(
                ToolCallTrace(
                    tool_name="search_metrics_glossary",
                    arguments={"query": prompt, "mode": rag_mode},
                    status="abstained" if rag_res.abstained else "ok",
                    output_summary="; ".join(rag_res.citations) if rag_res.citations else "Abstained",
                    latency_ms=1.0,
                )
            )
            return AgentResult(
                prompt=prompt,
                mode=mode,
                answer=rag_res.answer,
                abstained=rag_res.abstained,
                citations=rag_res.citations,
                tool_calls=traces,
            )

        # 2. Autonomous Weather + Policy + Dispatch workflow
        weather_intent = any(
            kw in norm for kw in ("clima", "tempo", "chuva", "tempestade", "weather", "rain", "storm")
        )
        alert_intent = any(
            kw in norm for kw in ("alerta", "ticket", "despacho", "alert", "dispatch", "acionar", "registrar")
        )
        if weather_intent and store_id:
            if mode != "v3_full_agent_api":
                rag_mode = "baseline" if mode == "v1_baseline" else "hybrid"
                rag_res = self.rag.query(prompt, mode=rag_mode, lang=lang)
                return AgentResult(
                    prompt=prompt,
                    mode=mode,
                    answer=(
                        "Live weather API tool and autonomous dispatch alerts are not enabled in this version.\n"
                        + rag_res.answer
                    ),
                    abstained=rag_res.abstained,
                    citations=rag_res.citations,
                    tool_calls=traces,
                )

            w_res = self._record_tool(
                traces,
                "fetch_store_weather",
                {"store_id": store_id},
                lambda: fetch_store_weather(
                    store_id, db_path=self.db_path, weather_fetcher=self.weather_fetcher
                ),
            )
            rag_res = self.rag.query(
                f"precipitation flood {store_id} weather alert sla", mode="hybrid", lang=lang
            )
            traces.append(
                ToolCallTrace(
                    tool_name="search_policy_docs",
                    arguments={"query": f"precipitation flood {store_id} weather alert sla"},
                    status="ok" if not rag_res.abstained else "abstained",
                    output_summary="; ".join(rag_res.citations),
                    latency_ms=1.0,
                )
            )
            tickets: List[str] = []
            if lang == "pt":
                lines = [
                    f"Consulta climatica para **{w_res.get('store_name', store_id)} ({store_id})**: "
                    f"precipitacao `{w_res.get('precipitation_mm_h', 0.0)} mm/h`, "
                    f"vento `{w_res.get('wind_km_h', 0.0)} km/h`, nivel de risco **`{w_res.get('risk')}`**."
                ]
            else:
                lines = [
                    f"Weather check for **{w_res.get('store_name', store_id)} ({store_id})**: "
                    f"precipitation `{w_res.get('precipitation_mm_h', 0.0)} mm/h`, "
                    f"wind `{w_res.get('wind_km_h', 0.0)} km/h`, risk level **`{w_res.get('risk')}`**."
                ]
            if w_res.get("risk") in {"HIGH", "MEDIUM"}:
                sev = "HIGH" if w_res.get("risk") == "HIGH" else "MEDIUM"
                reason = (
                    f"Weather risk {w_res.get('risk')} ({w_res.get('precipitation_mm_h', 0.0)} mm/h) "
                    f"detected for {store_id}; protocol POL-INC-003 triggered."
                )
                alert_res = self._record_tool(
                    traces,
                    "create_operational_alert",
                    {"store_id": store_id, "severity": sev, "reason": reason},
                    lambda: create_operational_alert(store_id, sev, reason, db_path=self.db_path),
                )
                if alert_res.get("ticket_id"):
                    tickets.append(alert_res["ticket_id"])
                    if lang == "pt":
                        lines.append(
                            f"Acao autonoma concluida: ticket de alerta criado **`{alert_res['ticket_id']}`** "
                            f"(severidade `{sev}`, status `{alert_res['status']}`)."
                        )
                    else:
                        lines.append(
                            f"Autonomous action completed: created alert ticket **`{alert_res['ticket_id']}`** "
                            f"(severity `{sev}`, status `{alert_res['status']}`)."
                        )
            else:
                lines.append(
                    "Condicoes normais (risco `LOW`); nenhum desvio ou alerta necessario."
                    if lang == "pt"
                    else "Conditions are normal (`LOW` risk); no rerouting or alert required."
                )

            if rag_res.citations:
                header = "Embasamento nas politicas:" if lang == "pt" else "Policy grounding:"
                lines.append(f"{header}\n" + rag_res.answer)

            return AgentResult(
                prompt=prompt,
                mode=mode,
                answer="\n\n".join(lines),
                citations=rag_res.citations,
                tool_calls=traces,
                created_tickets=tickets,
            )

        # 3. Demand surge simulation + autonomous capacity alert
        sim_intent = delta_pct is not None and any(
            kw in norm for kw in ("demanda", "subir", "aumentar", "simul", "surge", "capacidade", "overflow")
        )
        if sim_intent and delta_pct is not None:
            if mode == "v1_baseline":
                return AgentResult(
                    prompt=prompt,
                    mode=mode,
                    answer="Demand simulation tool not available in baseline mode.",
                    tool_calls=traces,
                )
            sim_res = self._record_tool(
                traces,
                "simulate_demand_scenario",
                {"delta_pct": delta_pct},
                lambda: simulate_demand_scenario(delta_pct, db_path=self.db_path),
            )
            rag_res = self.rag.query("demand surge capacity overflow alert 11900", mode="hybrid", lang=lang)
            traces.append(
                ToolCallTrace(
                    tool_name="search_policy_docs",
                    arguments={"query": "demand surge capacity overflow alert"},
                    status="ok",
                    output_summary="; ".join(rag_res.citations),
                    latency_ms=1.0,
                )
            )
            tickets = []
            if lang == "pt":
                lines = [
                    f"Simulacao de demanda (**{delta_pct:+.1f}%**): reposicao sobe de "
                    f"`{sim_res['baseline_replenishment_units']}` para `{sim_res['simulated_replenishment_units']}` unidades "
                    f"frente a capacidade de frota de `{sim_res['fleet_capacity_units']}` unidades "
                    f"(`{sim_res['capacity_utilization_pct']}%` de utilizacao). "
                    f"Custo estimado de rota: `R$ {sim_res['estimated_cost_brl']:.2f}` "
                    f"(baseline `R$ {sim_res['baseline_cost_brl']:.2f}`)."
                ]
            else:
                lines = [
                    f"Demand simulation (**{delta_pct:+.1f}%**): replenishment rises from "
                    f"`{sim_res['baseline_replenishment_units']}` to `{sim_res['simulated_replenishment_units']}` units "
                    f"against `{sim_res['fleet_capacity_units']}` units fleet capacity "
                    f"(`{sim_res['capacity_utilization_pct']}%` utilization). "
                    f"Estimated route cost: `R$ {sim_res['estimated_cost_brl']:.2f}` "
                    f"(baseline `R$ {sim_res['baseline_cost_brl']:.2f}`)."
                ]
            if mode == "v3_full_agent_api" and alert_intent and (sim_res["capacity_overflow"] or delta_pct > 25):
                sev = "HIGH" if sim_res["capacity_overflow"] else "MEDIUM"
                reason = (
                    f"Demand surge {delta_pct:+.1f}% ({sim_res['simulated_replenishment_units']} units, "
                    f"{sim_res['capacity_utilization_pct']}% utilization) requires contingency dispatch."
                )
                alert_res = self._record_tool(
                    traces,
                    "create_operational_alert",
                    {"store_id": "CD_01", "severity": sev, "reason": reason},
                    lambda: create_operational_alert("CD_01", sev, reason, db_path=self.db_path),
                )
                if alert_res.get("ticket_id"):
                    tickets.append(alert_res["ticket_id"])
                    if lang == "pt":
                        lines.append(
                            f"Acao autonoma concluida: alerta de capacidade/pico criado **`{alert_res['ticket_id']}`** "
                            f"em `CD_01` (severidade `{sev}`)."
                        )
                    else:
                        lines.append(
                            f"Autonomous action completed: created surge/capacity alert **`{alert_res['ticket_id']}`** "
                            f"at `CD_01` (severity `{sev}`)."
                        )
            if rag_res.citations:
                header = "Embasamento nas politicas:" if lang == "pt" else "Policy grounding:"
                lines.append(f"{header}\n" + rag_res.answer)
            return AgentResult(
                prompt=prompt,
                mode=mode,
                answer="\n\n".join(lines),
                citations=rag_res.citations,
                tool_calls=traces,
                created_tickets=tickets,
            )

        # 4. Operational SQL lookup (KPIs / routes / low stock / stores)
        sql_intent = bool(SQL_INTENT_PATTERN.search(norm))
        if sql_intent:
            if mode == "v1_baseline":
                rag_res = self.rag.query(prompt, mode="baseline", lang=lang)
                return AgentResult(
                    prompt=prompt,
                    mode=mode,
                    answer=rag_res.answer,
                    citations=rag_res.citations,
                    tool_calls=traces,
                )

            if "menor estoque" in norm or "lowest stock" in norm:
                sql = (
                    "SELECT id_local, nome, estoque_atual FROM lojas "
                    "WHERE tipo = 'Loja' ORDER BY estoque_atual ASC LIMIT 3"
                )
            elif "demanda prevista" in norm or "forecast" in norm:
                sql = (
                    "SELECT id_local, SUM(demanda_prevista) AS demanda_7d "
                    "FROM previsoes_demanda GROUP BY id_local ORDER BY demanda_7d DESC LIMIT 5"
                )
            else:
                sql = (
                    "SELECT COUNT(*) AS veiculos, ROUND(SUM(distancia_km), 2) AS distancia_km, "
                    "ROUND(SUM(custo_estimado_brl), 2) AS custo_brl, SUM(carga_total) AS carga_total "
                    "FROM rotas_otimizadas"
                )
            sql_res = self._record_tool(
                traces,
                "query_logistics_sql",
                {"sql": sql},
                lambda: query_logistics_sql(sql, db_path=self.db_path, enforce_readonly=True),
            )
            rows = sql_res.get("rows", [])
            ans = (
                f"Resultado da consulta SQL em `logistica.db` (`{sql_res.get('row_count', 0)}` linhas): {rows}"
                if lang == "pt"
                else f"SQL query result from `logistica.db` (`{sql_res.get('row_count', 0)}` rows): {rows}"
            )
            return AgentResult(
                prompt=prompt,
                mode=mode,
                answer=ans,
                citations=["[data/processed/logistica.db § SQLite Operational Tables]"],
                tool_calls=traces,
            )

        # 5. Default: Grounded Policy & Metrics RAG
        rag_mode = "baseline" if mode == "v1_baseline" else "hybrid"
        rag_res = self.rag.query(prompt, mode=rag_mode, lang=lang)
        traces.append(
            ToolCallTrace(
                tool_name="search_policy_docs",
                arguments={"query": prompt, "mode": rag_mode},
                status="abstained" if rag_res.abstained else "ok",
                output_summary="; ".join(rag_res.citations) if rag_res.citations else "Abstained",
                latency_ms=1.0,
            )
        )
        return AgentResult(
            prompt=prompt,
            mode=mode,
            answer=rag_res.answer,
            abstained=rag_res.abstained,
            citations=rag_res.citations,
            tool_calls=traces,
        )


def ask_copilot(prompt: str, lang: str = "pt") -> str:
    """Convenience entrypoint consumed by the Streamlit UI."""
    agent = LogisticsCopilotAgent()
    result = agent.run(prompt, mode="v3_full_agent_api", lang=lang)
    if not result.tool_calls:
        return result.answer
    trace_lines = [
        f"- `{tc.tool_name}` ({tc.status}, {tc.latency_ms} ms)"
        for tc in result.tool_calls
    ]
    header = "**Ferramentas executadas:**" if lang == "pt" else "**Executed tools:**"
    return result.answer + f"\n\n{header}\n" + "\n".join(trace_lines)
