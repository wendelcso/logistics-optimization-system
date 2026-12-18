"""FastAPI operational service exposing logistics KPIs, simulations, and alert tickets."""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import sqlite3
from typing import Any, Dict, List
import uuid

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


DB_PATH = Path(os.getenv("LOGISTICS_DB_PATH", "data/processed/logistica.db"))

app = FastAPI(
    title="Logistics Copilot Operational API",
    version="1.0.0",
    description="REST API for demand KPIs, route plans, surge simulation, and dispatch alerts.",
)


class SimulationRequest(BaseModel):
    """Demand surge simulation payload."""

    delta_pct: float = Field(..., ge=-50.0, le=300.0)


class AlertRequest(BaseModel):
    """Operational alert dispatch payload."""

    store_id: str = Field(..., min_length=2, max_length=32)
    severity: str = Field(..., pattern="^(LOW|MEDIUM|HIGH|CRITICAL)$")
    reason: str = Field(..., min_length=5, max_length=500)


def _connect(db_path: Path = DB_PATH, readonly: bool = False) -> sqlite3.Connection:
    if not db_path.exists():
        raise HTTPException(status_code=503, detail=f"Database not initialized at {db_path}")
    if readonly:
        uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
    else:
        conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def ensure_alerts_table(db_path: Path = DB_PATH) -> None:
    """Create the alertas_despacho table if it does not exist."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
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
        conn.commit()


@app.get("/health")
def health() -> Dict[str, Any]:
    """Return service and database readiness status."""
    return {
        "status": "ok",
        "database_ready": DB_PATH.exists(),
        "database_path": str(DB_PATH),
    }


@app.get("/kpis")
def get_kpis() -> Dict[str, Any]:
    """Return aggregate stores, forecast, fleet capacity, and routing KPIs."""
    with _connect(DB_PATH, readonly=True) as conn:
        stores_count = conn.execute(
            "SELECT COUNT(*) FROM lojas WHERE tipo = 'Loja'"
        ).fetchone()[0]
        forecast_total = conn.execute(
            "SELECT COALESCE(SUM(demanda_prevista), 0) FROM previsoes_demanda"
        ).fetchone()[0]
        fleet_capacity = conn.execute(
            "SELECT COALESCE(SUM(capacidade_unidades), 0) FROM frota"
        ).fetchone()[0]
        route_stats = conn.execute(
            """
            SELECT COUNT(*) AS vehicles_used,
                   COALESCE(SUM(distancia_km), 0.0) AS total_distance_km,
                   COALESCE(SUM(custo_estimado_brl), 0.0) AS total_cost_brl,
                   COALESCE(SUM(carga_total), 0) AS total_replenishment_units
            FROM rotas_otimizadas
            """
        ).fetchone()
    return {
        "stores_served": int(stores_count),
        "forecast_7d_units": int(forecast_total),
        "fleet_capacity_units": int(fleet_capacity),
        "vehicles_used": int(route_stats["vehicles_used"]),
        "total_distance_km": round(float(route_stats["total_distance_km"]), 2),
        "total_cost_brl": round(float(route_stats["total_cost_brl"]), 2),
        "total_replenishment_units": int(route_stats["total_replenishment_units"]),
    }


@app.get("/stores/{store_id}")
def get_store(store_id: str) -> Dict[str, Any]:
    """Return store metadata, stock, and 7-day forecast by store ID."""
    normalized_id = store_id.strip().upper()
    with _connect(DB_PATH, readonly=True) as conn:
        store = conn.execute(
            "SELECT * FROM lojas WHERE UPPER(id_local) = ?", (normalized_id,)
        ).fetchone()
        if not store:
            raise HTTPException(status_code=404, detail=f"Store {normalized_id} not found")
        forecast_7d = conn.execute(
            "SELECT COALESCE(SUM(demanda_prevista), 0) FROM previsoes_demanda WHERE UPPER(id_local) = ?",
            (normalized_id,),
        ).fetchone()[0]
    payload = dict(store)
    payload["forecast_7d_units"] = int(forecast_7d)
    payload["replenishment_needed"] = max(0, int(forecast_7d) - int(store["estoque_atual"]))
    return payload


@app.get("/routes")
def get_routes() -> List[Dict[str, Any]]:
    """Return optimized CVRP routes persisted by the optimizer."""
    with _connect(DB_PATH, readonly=True) as conn:
        rows = conn.execute("SELECT * FROM rotas_otimizadas").fetchall()
    return [dict(r) for r in rows]


@app.post("/simulate-demand")
def simulate_demand(req: SimulationRequest) -> Dict[str, Any]:
    """Simulate a percentage demand shift against fleet capacity and baseline cost."""
    with _connect(DB_PATH, readonly=True) as conn:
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
        fleet_capacity = conn.execute(
            "SELECT COALESCE(SUM(capacidade_unidades), 0) FROM frota"
        ).fetchone()[0]
        baseline_cost = conn.execute(
            "SELECT COALESCE(SUM(custo_estimado_brl), 0.0) FROM rotas_otimizadas"
        ).fetchone()[0]

    factor = 1.0 + (req.delta_pct / 100.0)
    base_replenish = 0
    sim_replenish = 0
    for row in rows:
        f7 = int(row["forecast_7d"])
        stock = int(row["estoque_atual"])
        base_replenish += max(0, f7 - stock)
        sim_replenish += max(0, int(round(f7 * factor)) - stock)

    utilization_pct = round((sim_replenish / max(1, int(fleet_capacity))) * 100.0, 2)
    overflow = sim_replenish > int(fleet_capacity) or utilization_pct >= 95.0
    cost_ratio = sim_replenish / max(1, base_replenish)
    estimated_cost = round(float(baseline_cost) * cost_ratio, 2)

    return {
        "delta_pct": req.delta_pct,
        "baseline_replenishment_units": base_replenish,
        "simulated_replenishment_units": sim_replenish,
        "fleet_capacity_units": int(fleet_capacity),
        "capacity_utilization_pct": utilization_pct,
        "capacity_overflow": overflow,
        "baseline_cost_brl": round(float(baseline_cost), 2),
        "estimated_cost_brl": estimated_cost,
    }


@app.post("/alerts")
def create_alert(req: AlertRequest) -> Dict[str, Any]:
    """Persist an operational dispatch alert ticket in SQLite."""
    ensure_alerts_table(DB_PATH)
    ticket_id = f"ALT-{uuid.uuid4().hex[:8].upper()}"
    created_at = datetime.now(timezone.utc).isoformat()
    with _connect(DB_PATH, readonly=False) as conn:
        conn.execute(
            """
            INSERT INTO alertas_despacho (ticket_id, store_id, severity, reason, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (ticket_id, req.store_id.upper(), req.severity, req.reason, "OPEN", created_at),
        )
        conn.commit()
    return {
        "ticket_id": ticket_id,
        "store_id": req.store_id.upper(),
        "severity": req.severity,
        "reason": req.reason,
        "status": "OPEN",
        "created_at": created_at,
    }
