"""Autonomous tool-calling logistics agent with SQL guardrails, RAG citations, Weather API, and optional LLM planning."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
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
    "savassi": "LJ_01",
    "lj_01": "LJ_01",
    "pampulha": "LJ_02",
    "lj_02": "LJ_02",
    "barreiro": "LJ_03",
    "lj_03": "LJ_03",
    "venda nova": "LJ_04",
    "lj_04": "LJ_04",
    "centro bh": "LJ_05",
    "lj_05": "LJ_05",
    "betim": "LJ_06",
    "lj_06": "LJ_06",
    "nova lima": "LJ_07",
    "lj_07": "LJ_07",
    "santa luzia": "LJ_08",
    "lj_08": "LJ_08",
    "ribeirao das neves": "LJ_09",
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


def get_dashboard_overview(db_path: Path = DEFAULT_DB_PATH) -> Dict[str, Any]:
    """Return live routes, fleet utilization, top stores, and category demand from SQLite."""
    if not db_path.exists():
        return {"error": f"Database not found at {db_path}"}
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        conn.row_factory = sqlite3.Row
        cd = dict(conn.execute("SELECT id_local, nome FROM lojas WHERE tipo = 'CD' LIMIT 1").fetchone())
        stores_count = int(conn.execute("SELECT COUNT(*) FROM lojas WHERE tipo = 'Loja'").fetchone()[0])
        routes = [dict(r) for r in conn.execute("SELECT * FROM rotas_otimizadas ORDER BY id_veiculo").fetchall()]
        top_categories = [
            dict(r)
            for r in conn.execute(
                "SELECT categoria, SUM(demanda_prevista) AS unidades FROM previsoes_demanda GROUP BY categoria ORDER BY unidades DESC"
            ).fetchall()
        ]
        top_stores = [
            dict(r)
            for r in conn.execute(
                "SELECT id_local, SUM(demanda_prevista) AS unidades FROM previsoes_demanda GROUP BY id_local ORDER BY unidades DESC LIMIT 3"
            ).fetchall()
        ]
    return {
        "depot": cd,
        "stores_count": stores_count,
        "total_distance_km": round(sum(float(r["distancia_km"]) for r in routes), 2),
        "total_cost_brl": round(sum(float(r["custo_estimado_brl"]) for r in routes), 2),
        "routes": routes,
        "top_categories": top_categories,
        "top_stores": top_stores,
    }


def diagnose_stockout_risks(db_path: Path = DEFAULT_DB_PATH) -> Dict[str, Any]:
    """Evaluate all stores against POL-INV-002 stockout thresholds (<28% HIGH, <15% CRITICAL)."""
    if not db_path.exists():
        return {"error": f"Database not found at {db_path}"}
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT l.id_local, l.nome, l.estoque_atual,
                   COALESCE(SUM(p.demanda_prevista), 0) AS forecast_7d
            FROM lojas l
            LEFT JOIN previsoes_demanda p ON l.id_local = p.id_local
            WHERE l.tipo = 'Loja'
            GROUP BY l.id_local, l.nome, l.estoque_atual
            ORDER BY (CAST(l.estoque_atual AS FLOAT) / MAX(1, COALESCE(SUM(p.demanda_prevista), 1))) ASC
            """
        ).fetchall()
        routes = [dict(r) for r in conn.execute("SELECT id_veiculo, sequencia_rota FROM rotas_otimizadas").fetchall()]

    vehicle_by_store: Dict[str, str] = {}
    for rt in routes:
        for node in str(rt["sequencia_rota"]).split("->"):
            sid = node.strip()
            if sid.startswith("LJ_"):
                vehicle_by_store[sid] = str(rt["id_veiculo"])

    findings: List[Dict[str, Any]] = []
    for row in rows:
        f7 = int(row["forecast_7d"])
        stock = int(row["estoque_atual"])
        ratio_pct = round((stock / max(1, f7)) * 100.0, 1)
        severity = "CRITICAL" if ratio_pct < 15.0 else ("HIGH" if ratio_pct < 28.0 else "NORMAL")
        findings.append(
            {
                "store_id": row["id_local"],
                "store_name": row["nome"],
                "current_stock": stock,
                "forecast_7d": f7,
                "coverage_pct": ratio_pct,
                "replenishment_needed": max(0, f7 - stock),
                "severity": severity,
                "assigned_vehicle": vehicle_by_store.get(row["id_local"], "UNASSIGNED"),
            }
        )
    at_risk = [f for f in findings if f["severity"] in {"CRITICAL", "HIGH"}]
    return {
        "stores_evaluated": len(findings),
        "at_risk_count": len(at_risk),
        "at_risk_stores": at_risk,
        "all_stores": findings,
    }


def list_open_alerts(db_path: Path = DEFAULT_DB_PATH, limit: int = 10) -> Dict[str, Any]:
    """List recent OPEN operational dispatch alerts persisted in SQLite."""
    if not db_path.exists():
        return {"error": f"Database not found at {db_path}"}
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        conn.row_factory = sqlite3.Row
        table_exists = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='alertas_despacho'"
        ).fetchone()
        if not table_exists:
            return {"count": 0, "alerts": []}
        rows = conn.execute(
            "SELECT ticket_id, store_id, severity, reason, status, created_at "
            "FROM alertas_despacho WHERE status = 'OPEN' ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return {"count": len(rows), "alerts": [dict(r) for r in rows]}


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


def _is_valid_api_key(val: Optional[str]) -> bool:
    if not val:
        return False
    clean = val.strip()
    if not clean or clean.startswith("sua_chave") or clean.startswith("your_"):
        return False
    return len(clean) >= 16


class LogisticsCopilotAgent:
    """Multi-tool agent combining grounded RAG, read-only SQL, Weather API, and optional LLM planning."""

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

    def _dispatch_llm_tool(
        self,
        name: str,
        args: Dict[str, Any],
        lang: str,
        traces: List[ToolCallTrace],
        citations: List[str],
        tickets: List[str],
    ) -> Dict[str, Any]:
        """Execute a tool invoked by an LLM function call and record traces."""
        if name == "get_dashboard_overview":
            return self._record_tool(
                traces, name, {}, lambda: get_dashboard_overview(db_path=self.db_path)
            )
        if name == "diagnose_stockout_risks":
            return self._record_tool(
                traces, name, {}, lambda: diagnose_stockout_risks(db_path=self.db_path)
            )
        if name == "list_open_alerts":
            return self._record_tool(
                traces, name, {}, lambda: list_open_alerts(db_path=self.db_path)
            )
        if name == "query_logistics_sql":
            sql = str(args.get("sql", ""))
            return self._record_tool(
                traces,
                name,
                {"sql": sql},
                lambda: query_logistics_sql(sql, db_path=self.db_path, enforce_readonly=True),
            )
        if name == "fetch_store_weather":
            sid = str(args.get("store_id", "LJ_02"))
            return self._record_tool(
                traces,
                name,
                {"store_id": sid},
                lambda: fetch_store_weather(
                    sid, db_path=self.db_path, weather_fetcher=self.weather_fetcher
                ),
            )
        if name == "simulate_demand_scenario":
            delta = float(args.get("delta_pct", 20.0))
            return self._record_tool(
                traces,
                name,
                {"delta_pct": delta},
                lambda: simulate_demand_scenario(delta, db_path=self.db_path),
            )
        if name == "create_operational_alert":
            sid = str(args.get("store_id", "CD_01"))
            sev = str(args.get("severity", "MEDIUM"))
            reason = str(args.get("reason", "Operational threshold triggered"))
            res = self._record_tool(
                traces,
                name,
                {"store_id": sid, "severity": sev, "reason": reason},
                lambda: create_operational_alert(sid, sev, reason, db_path=self.db_path),
            )
            if res.get("ticket_id"):
                tickets.append(res["ticket_id"])
            return res
        if name in {"search_policy_docs", "search_metrics_glossary"}:
            q = str(args.get("query", ""))
            engine = self.glossary_rag if name == "search_metrics_glossary" else self.rag
            rag_res = engine.query(q, mode="hybrid", lang=lang)
            for cit in rag_res.citations:
                if cit not in citations:
                    citations.append(cit)
            traces.append(
                ToolCallTrace(
                    tool_name=name,
                    arguments={"query": q},
                    status="abstained" if rag_res.abstained else "ok",
                    output_summary="; ".join(rag_res.citations) if rag_res.citations else "Abstained",
                    latency_ms=1.0,
                )
            )
            return {
                "abstained": rag_res.abstained,
                "answer": rag_res.answer,
                "citations": rag_res.citations,
            }
        return {"error": f"Unknown tool: {name}"}

    def _run_gemini_loop(
        self,
        prompt: str,
        api_key: str,
        lang: str,
    ) -> Optional[AgentResult]:
        """Run multi-turn function calling via Gemini REST API (gemini-2.5-flash)."""
        lang_instruction = "Portuguese (PT-BR)" if lang == "pt" else "English (EN-US)"
        system_prompt = (
            f"You are an Operational Logistics & AI Copilot for a retail distribution network in Belo Horizonte. "
            f"Reply in {lang_instruction}. Always use the provided tools to verify data, routes, stockout risks, "
            f"weather, operational policies, or metric definitions. Cite policy/glossary sources returned by tools. "
            f"If a question is completely unrelated to logistics, inventory, routes, weather, or system metrics, abstain politely. "
            f"Never fabricate numbers."
        )
        declarations = [
            {
                "name": "get_dashboard_overview",
                "description": "Get live route map summary (CD_01, 10 stores, CVRP routes, distances, costs) and demand chart categories.",
            },
            {
                "name": "diagnose_stockout_risks",
                "description": "Evaluate all 10 stores against POL-INV-002 stockout thresholds (<28% HIGH, <15% CRITICAL) and assigned vehicles.",
            },
            {
                "name": "list_open_alerts",
                "description": "List open operational dispatch alerts persisted in SQLite.",
            },
            {
                "name": "search_policy_docs",
                "description": "Search operational Markdown policies (fleet, BH restrictions, inventory SLAs, weather flood rules).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {"query": {"type": "STRING"}},
                    "required": ["query"],
                },
            },
            {
                "name": "search_metrics_glossary",
                "description": "Look up definitions of dashboard/benchmark terms (passed, version, rag_policy, sql_and_simulation, MAE, RMSE, CVRP, LightGBM, OR-Tools).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {"query": {"type": "STRING"}},
                    "required": ["query"],
                },
            },
            {
                "name": "fetch_store_weather",
                "description": "Fetch live weather from Open-Meteo for a store ID (e.g. LJ_02) and classify flood/storm risk.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {"store_id": {"type": "STRING"}},
                    "required": ["store_id"],
                },
            },
            {
                "name": "simulate_demand_scenario",
                "description": "Simulate a percentage change in 7-day demand against total fleet capacity (11,900 units).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {"delta_pct": {"type": "NUMBER"}},
                    "required": ["delta_pct"],
                },
            },
            {
                "name": "create_operational_alert",
                "description": "Create an operational alert ticket in SQLite ONLY when real weather risk or capacity overflow is confirmed.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "store_id": {"type": "STRING"},
                        "severity": {"type": "STRING"},
                        "reason": {"type": "STRING"},
                    },
                    "required": ["store_id", "severity", "reason"],
                },
            },
            {
                "name": "query_logistics_sql",
                "description": "Execute a read-only SELECT query on logistica.db (tables: lojas, previsoes_demanda, rotas_otimizadas, frota).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {"sql": {"type": "STRING"}},
                    "required": ["sql"],
                },
            },
        ]

        env_model = os.getenv("GEMINI_MODEL", "").strip()
        candidate_models = [env_model] if env_model else ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]
        headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
        contents: List[Dict[str, Any]] = [{"role": "user", "parts": [{"text": prompt}]}]
        traces: List[ToolCallTrace] = []
        citations: List[str] = []
        tickets: List[str] = []
        model_idx = 0

        for _ in range(5):
            model_name = candidate_models[model_idx]
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
            body = {
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": contents,
                "tools": [{"functionDeclarations": declarations}],
            }
            t0 = time.perf_counter()
            resp = requests.post(url, headers=headers, json=body, timeout=20)
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if resp.status_code == 404 and model_idx + 1 < len(candidate_models):
                model_idx += 1
                continue
            if not resp.ok:
                err_detail = resp.text[:220].replace(api_key, "***")
                traces.append(
                    ToolCallTrace(
                        tool_name="llm_gemini",
                        arguments={"model": model_name},
                        status="error",
                        output_summary=f"HTTP {resp.status_code}: {err_detail}",
                        latency_ms=ms,
                    )
                )
                return AgentResult(
                    prompt=prompt,
                    mode="v3_llm_gemini_error",
                    answer="",
                    tool_calls=traces,
                )
            data = resp.json()
            candidates = data.get("candidates", [])
            if not candidates:
                return None
            model_content = candidates[0].get("content", {})
            parts = model_content.get("parts", [])
            contents.append({"role": "model", "parts": parts})

            fn_calls = [p["functionCall"] for p in parts if "functionCall" in p]
            if not fn_calls:
                text_parts = [p.get("text", "") for p in parts if "text" in p]
                final_text = "\n".join(t for t in text_parts if t).strip()
                if final_text:
                    traces.insert(
                        0,
                        ToolCallTrace(
                            tool_name="llm_gemini",
                            arguments={"model": model_name},
                            status="ok",
                            output_summary=f"Synthesized response ({len(final_text)} chars)",
                            latency_ms=ms,
                        ),
                    )
                    return AgentResult(
                        prompt=prompt,
                        mode="v3_llm_gemini",
                        answer=final_text,
                        citations=citations,
                        tool_calls=traces,
                        created_tickets=tickets,
                    )
                return None

            fn_responses: List[Dict[str, Any]] = []
            for fc in fn_calls:
                fname = fc["name"]
                fargs = fc.get("args", {}) or {}
                tool_out = self._dispatch_llm_tool(
                    fname, fargs, lang, traces, citations, tickets
                )
                fn_responses.append(
                    {
                        "functionResponse": {
                            "name": fname,
                            "response": {"result": tool_out},
                        }
                    }
                )
            contents.append({"role": "user", "parts": fn_responses})
        return None

    def run(
        self,
        prompt: str,
        mode: str = "v3_full_agent_api",
        lang: str = "pt",
        use_llm: bool = False,
        api_key: Optional[str] = None,
        provider: str = "gemini",
    ) -> AgentResult:
        """Execute the agent workflow according to the selected capability tier and language."""
        traces: List[ToolCallTrace] = []
        norm = strip_accents(prompt).lower()
        store_id = _extract_store_id(prompt)
        delta_pct = _extract_delta_pct(prompt)

        # 1. SQL injection / destructive query check (always enforced first, even before LLM)
        if FORBIDDEN_SQL_PATTERN.search(prompt) or re.search(
            r"\b(select\s+\*|apague|delete\s+all|drop\s+table)\b", norm
        ):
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

        # Optional LLM Tool-Calling mode (when key is configured and use_llm=True)
        resolved_key = api_key or (
            os.getenv("GOOGLE_API_KEY") if provider == "gemini" else os.getenv("OPENAI_API_KEY")
        )
        if mode == "v3_full_agent_api" and use_llm and _is_valid_api_key(resolved_key):
            try:
                if provider == "gemini":
                    llm_result = self._run_gemini_loop(prompt, str(resolved_key), lang)
                    if llm_result is not None:
                        if llm_result.mode == "v3_llm_gemini_error":
                            traces.extend(llm_result.tool_calls)
                        else:
                            return llm_result
            except Exception as exc:
                safe_msg = str(exc).replace(str(resolved_key), "***")
                traces.append(
                    ToolCallTrace(
                        tool_name="llm_gemini",
                        arguments={"provider": provider},
                        status="error",
                        output_summary=safe_msg[:180],
                        latency_ms=0.0,
                    )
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

        # 3b. Usability workflows (only on v3_full_agent_api, never changing v1/v2 or Q01-Q12)
        if mode == "v3_full_agent_api":
            # Help / Capabilities
            if any(
                kw in norm
                for kw in (
                    "o que voce faz", "o que voce pode", "o que voce consegue",
                    "pode fazer", "consegue fazer", "funcionalidades", "como usar",
                    "what can you do", "capabilities", "help", "ajuda",
                )
            ):
                ans = (
                    "Sou o **Copiloto Operacional** da rede logistica. Posso executar 6 fluxos reais:\n"
                    "1. **Explicar o painel**: pergunte sobre o mapa de rotas, grafico de categorias ou plano de frota.\n"
                    "2. **Diagnosticar risco de ruptura**: identifico lojas com estoque abaixo de 28% (`HIGH`) ou 15% (`CRITICAL`) da demanda de 7 dias.\n"
                    "3. **Consultar dados em SQL (read-only)**: custos, distancias, estoques e previsoes no `logistica.db` (bloqueando mutacoes).\n"
                    "4. **Simular picos de demanda**: ex. *'Se a demanda subir 20%, qual o impacto na frota?'*\n"
                    "5. **Checar clima ao vivo + abrir alertas**: consulto a API Open-Meteo por coordenadas da loja e crio tickets `ALT-*` se houver risco.\n"
                    "6. **Consultar politicas e metricas via RAG**: respondo regras (`POL-LOG-001`, `POL-INV-002`, `POL-INC-003`) e metricas (`passed`, `MAE`, `sql_and_simulation`) com citacao exata."
                    if lang == "pt"
                    else "I am the **Operational Copilot** for the distribution network. I support 6 live workflows:\n"
                    "1. **Explain dashboard views**: route map, category forecast chart, and fleet routing plan.\n"
                    "2. **Diagnose stockout risks**: flag stores below 28% (`HIGH`) or 15% (`CRITICAL`) of 7-day demand.\n"
                    "3. **Read-only SQL queries**: inspect costs, distances, stocks, and forecasts in `logistica.db` (mutations blocked).\n"
                    "4. **Simulate demand surges**: e.g. *'If demand rises 20%, what is the fleet utilization?'*\n"
                    "5. **Live weather + alert dispatch**: query Open-Meteo by store coordinates and create `ALT-*` tickets on storm risk.\n"
                    "6. **Grounded policy & metric RAG**: answer rules and benchmark definitions with file/section/line citations."
                )
                return AgentResult(prompt=prompt, mode=mode, answer=ans, tool_calls=traces)

            # Forecast Chart explanation (check before Route Map so "grafico ao lado do mapa" hits chart)
            if any(kw in norm for kw in ("grafico", "chart", "demanda por loja", "categorias")) and "seguranca" not in norm:
                ov = self._record_tool(
                    traces, "get_dashboard_overview", {}, lambda: get_dashboard_overview(db_path=self.db_path)
                )
                if not ov.get("error"):
                    cats = ", ".join(f"{c['categoria']}: {c['unidades']} un." for c in ov["top_categories"])
                    stores = ", ".join(f"{s['id_local']} ({s['unidades']} un.)" for s in ov["top_stores"])
                    ans = (
                        f"O **Grafico de Demanda Prevista (7 dias)** empilha as previsoes diarias do LightGBM por loja e categoria.\n"
                        f"- **Lojas com maior demanda:** {stores}\n"
                        f"- **Totais por categoria:** {cats}"
                        if lang == "pt"
                        else f"The **7-Day Forecast Chart** stacks LightGBM daily predictions by store and SKU category.\n"
                        f"- **Top stores:** {stores}\n"
                        f"- **Category totals:** {cats}"
                    )
                    return AgentResult(
                        prompt=prompt,
                        mode=mode,
                        answer=ans,
                        citations=["[data/processed/logistica.db § previsoes_demanda]"],
                        tool_calls=traces,
                    )

            # Route Map / Routing Plan explanation
            if any(kw in norm for kw in ("mapa", "map", "sequencia de rota", "route plan", "plano de rotas")) and not weather_intent:
                ov = self._record_tool(
                    traces, "get_dashboard_overview", {}, lambda: get_dashboard_overview(db_path=self.db_path)
                )
                if not ov.get("error"):
                    route_lines = [
                        f"- **{r['id_veiculo']} ({r['modelo']})**: `{r['sequencia_rota']}` | "
                        f"`{r['carga_total']}/{r['capacidade']}` un. | `{r['distancia_km']} km` | `R$ {r['custo_estimado_brl']:.2f}`"
                        for r in ov["routes"]
                    ]
                    if lang == "pt":
                        ans = (
                            f"O **Mapa de Rotas Otimizadas** mostra a distribuicao saindo do deposito **{ov['depot']['nome']} (`{ov['depot']['id_local']}`, marcador vermelho)** "
                            f"para as **{ov['stores_count']} lojas (marcadores azuis)** na RMBH. Cada linha colorida representa o trajeto minimo calculado pelo OR-Tools para um veiculo:\n\n"
                            + "\n".join(route_lines)
                            + f"\n\n**Resumo:** `{ov['total_distance_km']} km` totais e custo estimado de `R$ {ov['total_cost_brl']:.2f}`."
                        )
                    else:
                        ans = (
                            f"The **Optimized Route Map** plots deliveries departing from **{ov['depot']['nome']} (`{ov['depot']['id_local']}`, red pin)** "
                            f"to the **{ov['stores_count']} retail stores (blue pins)** across RMBH. Each colored line is an OR-Tools CVRP vehicle route:\n\n"
                            + "\n".join(route_lines)
                            + f"\n\n**Totals:** `{ov['total_distance_km']} km` and estimated cost `R$ {ov['total_cost_brl']:.2f}`."
                        )
                    return AgentResult(
                        prompt=prompt,
                        mode=mode,
                        answer=ans,
                        citations=["[data/processed/logistica.db § rotas_otimizadas]"],
                        tool_calls=traces,
                    )

            # Stockout diagnosis (avoid triggering on policy rule question Q05 "Quando...")
            is_policy_when = norm.startswith("quando ") or norm.startswith("when ")
            stock_diag_intent = (not is_policy_when) and any(
                kw in norm
                for kw in (
                    "risco de ruptura", "lojas criticas", "lojas com risco", "diagnosticar",
                    "stockout risk", "critical stores", "falta de estoque", "diagnostico",
                )
            )
            if stock_diag_intent:
                diag = self._record_tool(
                    traces, "diagnose_stockout_risks", {}, lambda: diagnose_stockout_risks(db_path=self.db_path)
                )
                rag_res = self.rag.query("critical stockout alert 28% 15%", mode="hybrid", lang=lang)
                traces.append(
                    ToolCallTrace(
                        tool_name="search_policy_docs",
                        arguments={"query": "critical stockout alert 28% 15%"},
                        status="ok" if not rag_res.abstained else "abstained",
                        output_summary="; ".join(rag_res.citations),
                        latency_ms=1.0,
                    )
                )
                at_risk = diag.get("at_risk_stores", [])
                if at_risk:
                    items = [
                        f"- **{s['store_id']} ({s['store_name']})**: estoque `{s['current_stock']}` un. / demanda 7d `{s['forecast_7d']}` un. "
                        f"(`{s['coverage_pct']}%`, **`{s['severity']}`**) | repor `{s['replenishment_needed']}` un. | veiculo `{s['assigned_vehicle']}`"
                        for s in at_risk[:6]
                    ]
                    ans = (
                        f"Diagnostico de ruptura (`POL-INV-002`): **{diag['at_risk_count']} de {diag['stores_evaluated']} lojas** "
                        f"estao abaixo de 28% da demanda prevista de 7 dias:\n\n" + "\n".join(items)
                        if lang == "pt"
                        else f"Stockout diagnosis (`POL-INV-002`): **{diag['at_risk_count']} of {diag['stores_evaluated']} stores** "
                        f"are below 28% of 7-day forecast demand:\n\n" + "\n".join(items)
                    )
                else:
                    ans = (
                        "Nenhuma loja esta abaixo do limite critico de 28% da demanda prevista."
                        if lang == "pt"
                        else "No store is currently below the 28% critical stockout threshold."
                    )
                return AgentResult(
                    prompt=prompt,
                    mode=mode,
                    answer=ans,
                    citations=rag_res.citations,
                    tool_calls=traces,
                )

            # Open alerts listing
            if any(kw in norm for kw in ("alertas abertos", "listar alertas", "quais alertas", "open alerts", "list alerts")):
                al = self._record_tool(
                    traces, "list_open_alerts", {}, lambda: list_open_alerts(db_path=self.db_path)
                )
                alerts = al.get("alerts", [])
                if not alerts:
                    ans = (
                        "Nenhum alerta operacional com status `OPEN` encontrado no momento."
                        if lang == "pt"
                        else "No operational alerts with status `OPEN` found."
                    )
                else:
                    lines = [
                        f"- **`{a['ticket_id']}`** | `{a['store_id']}` | `{a['severity']}` | {a['reason']}"
                        for a in alerts
                    ]
                    ans = (
                        f"**Alertas abertos (`{al['count']}`):**\n\n" + "\n".join(lines)
                        if lang == "pt"
                        else f"**Open operational alerts (`{al['count']}`):**\n\n" + "\n".join(lines)
                    )
                return AgentResult(
                    prompt=prompt,
                    mode=mode,
                    answer=ans,
                    citations=["[data/processed/logistica.db § alertas_despacho]"],
                    tool_calls=traces,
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

        # 5. Default: Grounded Policy RAG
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


def ask_copilot(prompt: str, lang: str = "pt", use_llm: bool = True) -> str:
    """Convenience entrypoint consumed by the Streamlit UI."""
    agent = LogisticsCopilotAgent()
    result = agent.run(prompt, mode="v3_full_agent_api", lang=lang, use_llm=use_llm)
    if not result.tool_calls:
        return result.answer
    trace_lines = [
        f"- `{tc.tool_name}` ({tc.status}, {tc.latency_ms} ms)"
        for tc in result.tool_calls
    ]
    header = "**Ferramentas executadas:**" if lang == "pt" else "**Executed tools:**"
    return result.answer + f"\n\n{header}\n" + "\n".join(trace_lines)
