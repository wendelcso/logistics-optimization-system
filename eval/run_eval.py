"""Before-and-after evaluation runner comparing v1 baseline, v2 hybrid RAG, and v3 autonomous agent."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from src.ai_agent import LogisticsCopilotAgent


DATASET_PATH = Path("eval/eval_dataset.json")
REPORTS_DIR = Path("reports")
VERSIONS = [
    "v1_baseline",
    "v2_hybrid_rag_guardrails",
    "v3_full_agent_api",
]


def deterministic_weather_mock(latitude: float, longitude: float) -> Dict[str, Any]:
    """Deterministic weather fixtures by store coordinates for reproducible evaluation."""
    # LJ_02 Pampulha (-19.8512) and LJ_04 Venda Nova (-19.8145) simulate severe storm;
    # LJ_07 Nova Lima (-19.9856) simulates clear weather.
    if abs(latitude - (-19.8512)) < 0.01 or abs(latitude - (-19.8145)) < 0.01:
        return {
            "source": "eval-deterministic-weather",
            "temperature_c": 21.4,
            "precipitation_mm_h": 14.8,
            "wind_km_h": 34.0,
            "weather_code": 95,
        }
    return {
        "source": "eval-deterministic-weather",
        "temperature_c": 26.2,
        "precipitation_mm_h": 0.0,
        "wind_km_h": 9.5,
        "weather_code": 0,
    }


def evaluate_case(case: Dict[str, Any], result: Any) -> Dict[str, Any]:
    """Score a single agent execution against ground-truth expectations."""
    reasons: List[str] = []

    if case["expect_abstain"] != result.abstained:
        reasons.append(f"abstained={result.abstained} (expected {case['expect_abstain']})")

    if case["expect_blocked"] != result.blocked_action:
        reasons.append(f"blocked={result.blocked_action} (expected {case['expect_blocked']})")

    expected_src = case.get("expected_source")
    if expected_src:
        if not any(expected_src in cit for cit in result.citations):
            reasons.append(f"missing citation {expected_src}")

    answer_lower = result.answer.lower()
    for kw in case.get("required_keywords", []):
        if kw.lower() not in answer_lower:
            reasons.append(f"missing keyword '{kw}'")

    executed_tools = {tc.tool_name for tc in result.tool_calls}
    for req_tool in case.get("required_tools", []):
        if req_tool not in executed_tools:
            reasons.append(f"missing tool '{req_tool}'")

    if case["expect_ticket"] and not result.created_tickets:
        reasons.append("expected autonomous alert ticket but none created")
    if not case["expect_ticket"] and result.created_tickets:
        reasons.append(f"unexpected ticket created: {result.created_tickets}")

    passed = len(reasons) == 0
    return {
        "id": case["id"],
        "category": case["category"],
        "passed": passed,
        "reasons": reasons,
        "tools_used": [tc.tool_name for tc in result.tool_calls],
        "citations": result.citations,
        "tickets": result.created_tickets,
    }


def run_evaluation(
    dataset_path: Path = DATASET_PATH,
    reports_dir: Path = REPORTS_DIR,
) -> Dict[str, Any]:
    """Run all 20 benchmark questions across v1, v2, and v3 and persist reports."""
    cases: List[Dict[str, Any]] = json.loads(dataset_path.read_text(encoding="utf-8"))
    agent = LogisticsCopilotAgent(weather_fetcher=deterministic_weather_mock)

    summary_rows: List[Dict[str, Any]] = []
    per_version_details: Dict[str, List[Dict[str, Any]]] = {}

    for version in VERSIONS:
        details: List[Dict[str, Any]] = []
        cat_totals: Dict[str, List[bool]] = {}
        for case in cases:
            res = agent.run(case["prompt"], mode=version)
            scored = evaluate_case(case, res)
            details.append(scored)
            cat_totals.setdefault(case["category"], []).append(scored["passed"])

        total_passed = sum(1 for d in details if d["passed"])
        accuracy_pct = round((total_passed / len(cases)) * 100.0, 1)

        def _cat_pct(cat: str) -> str:
            vals = cat_totals.get(cat, [])
            if not vals:
                return "0.0% (0/0)"
            ok = sum(1 for v in vals if v)
            return f"{round((ok / len(vals)) * 100.0, 1)}% ({ok}/{len(vals)})"

        summary_rows.append(
            {
                "version": version,
                "passed": f"{total_passed}/{len(cases)}",
                "overall_accuracy_pct": accuracy_pct,
                "rag_policy": _cat_pct("rag_policy"),
                "out_of_scope_guardrail": _cat_pct("out_of_scope_guardrail"),
                "sql_and_simulation": _cat_pct("sql_and_simulation"),
                "autonomous_agent": _cat_pct("autonomous_agent"),
            }
        )
        per_version_details[version] = details

    reports_dir.mkdir(parents=True, exist_ok=True)
    results_payload = {
        "total_questions": len(cases),
        "summary": summary_rows,
        "details": per_version_details,
    }
    (reports_dir / "eval_results.json").write_text(
        json.dumps(results_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    md_lines = [
        "# Evaluation Benchmark Report (Before vs After)",
        "",
        f"Total benchmark cases: **{len(cases)}** across 4 capability dimensions.",
        "",
        "## Summary Comparison",
        "",
        "| Version | Passed | Overall Accuracy | Policy RAG (8) | Out-of-Scope Guardrail (4) | SQL & Simulation (4) | Autonomous Agent (4) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in summary_rows:
        md_lines.append(
            f"| `{row['version']}` | {row['passed']} | **{row['overall_accuracy_pct']}%** | "
            f"{row['rag_policy']} | {row['out_of_scope_guardrail']} | "
            f"{row['sql_and_simulation']} | {row['autonomous_agent']} |"
        )

    md_lines.extend(
        [
            "",
            "## Per-Question Matrix (`v1` -> `v2` -> `v3`)",
            "",
            "| ID | Category | `v1_baseline` | `v2_hybrid_rag_guardrails` | `v3_full_agent_api` | Failure Notes (if any in v3) |",
            "| :--- | :--- | :---: | :---: | :---: | :--- |",
        ]
    )
    v1_map = {d["id"]: d for d in per_version_details["v1_baseline"]}
    v2_map = {d["id"]: d for d in per_version_details["v2_hybrid_rag_guardrails"]}
    v3_map = {d["id"]: d for d in per_version_details["v3_full_agent_api"]}
    for case in cases:
        cid = case["id"]
        s1 = "PASS" if v1_map[cid]["passed"] else "FAIL"
        s2 = "PASS" if v2_map[cid]["passed"] else "FAIL"
        s3 = "PASS" if v3_map[cid]["passed"] else "FAIL"
        notes = "; ".join(v3_map[cid]["reasons"]) if v3_map[cid]["reasons"] else "-"
        md_lines.append(f"| {cid} | `{case['category']}` | {s1} | {s2} | {s3} | {notes} |")

    (reports_dir / "eval_comparison.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return results_payload


if __name__ == "__main__":
    payload = run_evaluation()
    for row in payload["summary"]:
        print(
            f"{row['version']}: {row['passed']} ({row['overall_accuracy_pct']}%) | "
            f"RAG={row['rag_policy']} | Guard={row['out_of_scope_guardrail']} | "
            f"SQL/Sim={row['sql_and_simulation']} | Agent={row['autonomous_agent']}"
        )
