# Inventory Replenishment & Store SLA Policy

**Document ID:** `POL-INV-002`  
**Effective Scope:** Replenishment planning for 5 SKU categories (`Bebidas`, `Alimentos`, `Limpeza`, `Higiene`, `Padaria`) across stores `LJ_01` through `LJ_10`.

## 1. Category Safety Stock & Perishability SLAs

- **Padaria (`SKU_05`):** Maximum shelf-life SLA requires **daily or 24-hour replenishment** windows with a safety stock buffer of **15%** above predicted 7-day demand.
- **Bebidas (`SKU_01`) & Alimentos (`SKU_02`):** Standard safety stock buffer of **20%** above baseline 7-day forecast to absorb Friday and Saturday demand peaks (+20% to +35% seasonal multiplier).
- **Limpeza (`SKU_03`) & Higiene (`SKU_04`):** Minimum safety stock buffer of **10%** above 7-day forecast.

## 2. Reorder Point & Stockout Thresholds

- **Reorder Formula:** `replenishment_needed = max(0, forecast_7d + safety_buffer - current_stock)`.
- **Critical Stockout Alert (`HIGH` severity):** Triggered immediately whenever a store's `current_stock` drops below **2 days of average daily demand** (approximately **28% of its 7-day forecast**).
- **Emergency Transfer (`CRITICAL` severity):** If `current_stock` falls below **15% of 7-day demand**, `CD_01` must dispatch an express `VUC Urbano` replenishment within **4 hours**.

## 3. Demand Surge & Scenario Planning Rules

- **Moderate Surge (+15% to +25%):** Recalculate 7-day replenishment across all stores and re-run CVRP routing with remaining slack in `Toco 3/4` and `Truck Pesado` vehicles.
- **Severe Surge (> +25% or +30% scenario):** Any simulated demand increase above **+25%** requires checking total fleet capacity (`11,900` units), creating a `SURGE_PLANNING` dispatch alert, and reserving contingency stock at `CD_01`.
