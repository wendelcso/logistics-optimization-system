# Incident Response & Weather Disruption Protocol

**Document ID:** `POL-INC-003`  
**Effective Scope:** Real-time weather monitoring and route disruption handling across Contagem, Belo Horizonte, Betim, Nova Lima, Santa Luzia, Ribeirao das Neves, and Sabara.

## 1. Precipitation Thresholds & Weather Risk Levels

- **Normal (`LOW` risk):** Precipitation strictly below **2.0 mm/h** and wind gusts below **40 km/h**. Standard CVRP routes proceed without modification.
- **Moderate Rain (`MEDIUM` risk):** Precipitation between **2.0 mm/h and 10.0 mm/h**. Drivers must add a **+20% transit time buffer** on metropolitan arterial roads.
- **Severe Storm (`HIGH` / `CRITICAL` risk):** Precipitation at or above **10.0 mm/h** (or WMO weather codes `65`, `82`, `95`, `96`, `99`). Dispatchers must halt non-essential deliveries to flood-prone zones and issue an automated `WEATHER_DISRUPTION` operational alert.

## 2. Flood-Prone Store Zones (RMBH)

- **High-Risk Flood Corridors:** `LJ_02` (Pampulha — Avenida Antonio Carlos / Lagoa), `LJ_03` (Barreiro — Ribeirao Arrudas corridor), `LJ_04` (Venda Nova — Avenida Vilarinho), and `LJ_10` (Sabara — Rio das Velhas access).
- When `HIGH` or `CRITICAL` weather alerts occur in `LJ_02`, `LJ_03`, `LJ_04`, or `LJ_10`, `VUC Urbano` vehicles must be rerouted away from valley avenues or rescheduled by up to **6 hours**.

## 3. Operational Alert Escalation & Customer Notification

- **Alert Ticket Creation:** Every automated weather or capacity incident must register an alert record in the dispatch database (`alertas_despacho`) containing `store_id`, `severity`, `reason`, and UTC timestamp.
- **Notification SLA:** Store managers must be notified within **15 minutes** for `HIGH`/`CRITICAL` alerts, and alternative delivery ETA must be published within **30 minutes**.
