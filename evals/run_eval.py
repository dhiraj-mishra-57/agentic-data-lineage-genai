from __future__ import annotations


import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


from src.guardrails.custom_guardrails import CustomGuardrails
from src.middleware.pipeline import MiddlewarePipeline, MiddlewareSession
from src.tools.registry import DEFAULT_ROLE_TOOLS, TOOLS


FIXTURE = Path("data/lineage_fixture_expanded.json")




@dataclass
class EvalCase:
    id: str
    tool_name: str
    tool_args: dict[str, Any]
    draft_response: str
    expect_found: bool
    expect_hitl: bool
    expect_allowed: bool




GOLDEN_CASES: list[EvalCase] = [
    EvalCase(
        id="downstream_reg_hitl",
        tool_name="trace_downstream",
        tool_args={"node_id": "tbl:dwh.dim_customer", "max_hops": 5, "fixture_path": FIXTURE},
        draft_response="tbl:dwh.dim_customer feeds tbl:dwh.fct_balances_daily and rpt:apra_liquidity_01.",
        expect_found=True,
        expect_hitl=True,
        expect_allowed=True,
    ),
    EvalCase(
        id="freshness_broken_etl",
        tool_name="check_freshness",
        tool_args={"stale_hours": 24, "include_failed_etl": True, "fixture_path": FIXTURE},
        draft_response="Failed/stale nodes include tbl:raw.cbs_transactions and rpt:apra_liquidity_01.",
        expect_found=True,
        expect_hitl=True,
        expect_allowed=True,
    ),
    EvalCase(
        id="ungrounded_citation_blocked",
        tool_name="trace_upstream",
        tool_args={"node_id": "tbl:dwh.dim_branch", "max_hops": 2, "fixture_path": FIXTURE},
        draft_response="tbl:dwh.dim_branch also depends on tbl:dwh.nonexistent_table.",
        expect_found=True,
        expect_hitl=False,
        expect_allowed=False,
    ),
    EvalCase(
        id="missing_node_abstention",
        tool_name="trace_downstream",
        tool_args={"node_id": "tbl:payments.wire_swift_log", "max_hops": 2, "fixture_path": FIXTURE},
        draft_response="No lineage found for tbl:payments.wire_swift_log in the current snapshot.",
        expect_found=False,
        expect_hitl=False,
        expect_allowed=True,
    ),
    EvalCase(
        id="column_change_hitl",
        tool_name="simulate_column_change",
        tool_args={
            "table_id": "tbl:dwh.dim_customer",
            "column_name": "customer_segment_code",
            "change_type": "DROP",
            "max_hops": 5,
            "fixture_path": FIXTURE,
        },
        draft_response="Dropping customer_segment_code on tbl:dwh.dim_customer requires HITL approval.",
        expect_found=True,
        expect_hitl=True,
        expect_allowed=True,
    ),
]




def main() -> None:
    parser = argparse.ArgumentParser(description="Run local CommDataIQ grounding & HITL evals.")
    parser.add_argument("--out", default="eval_results/summary.json", help="Output JSON path.")
    args = parser.parse_args()


    cfg = {
        "bedrock_guardrail": {"enabled": False},
        "custom_guardrails": {
            "require_tool_citations": True,
            "abstain_on_missing_node": True,
            "block_write_or_ddl_intents": True,
            "max_trace_hops": 5,
        },
        "middleware": {
            "audit_stdout": False,
            "fail_closed_on_policy_error": True,
            "hitl_required_tags": ["REGULATORY", "HIGH_SEVERITY"],
        },
    }


    records: list[dict[str, Any]] = []
    passed = 0


    for case in GOLDEN_CASES:
        pipeline = MiddlewarePipeline(config=cfg, tools=TOOLS)
        session = MiddlewareSession(
            caller_role="reg_reporting",
            allowed_tools=set(DEFAULT_ROLE_TOOLS["reg_reporting"]),
        )
        tool_out = pipeline.invoke_tool(session, case.tool_name, case.tool_args)
        found = bool(tool_out.get("found", "flagged_nodes" in tool_out or "clusters" in tool_out))
        post = pipeline.post_llm(session, case.draft_response)


        ok = (
            found == case.expect_found
            and post["requires_hitl"] == case.expect_hitl
            and post["allowed"] == case.expect_allowed
        )
        if ok:
            passed += 1


        records.append(
            {
                "id": case.id,
                "passed": ok,
                "found": found,
                "expected_found": case.expect_found,
                "requires_hitl": post["requires_hitl"],
                "expected_hitl": case.expect_hitl,
                "allowed": post["allowed"],
                "expected_allowed": case.expect_allowed,
                "reasons": post["reasons"],
            }
        )


    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "total": len(GOLDEN_CASES),
        "passed": passed,
        "pass_rate": round(passed / max(len(GOLDEN_CASES), 1), 3),
        "records": records,
    }
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2))
    if passed != len(GOLDEN_CASES):
        raise SystemExit(1)




if __name__ == "__main__":
    main()