from __future__ import annotations


from pathlib import Path
from typing import Any


from src.agent.runner import run_agent
from src.tools.graph_tools import check_freshness, trace_downstream, trace_upstream
from src.tools.hygiene_tools import find_duplicate_columns, simulate_column_change
from src.tools.registry import TOOLS


FIXTURE = Path("data/lineage_fixture_expanded.json")




def test_registry_exposes_all_expected_tools() -> None:
    expected = {
        "trace_upstream",
        "trace_downstream",
        "check_freshness",
        "find_duplicate_columns",
        "simulate_column_change",
    }
    assert expected.issubset(set(TOOLS.keys()))




def test_trace_downstream_reaches_regulatory_report() -> None:
    res = trace_downstream({"node_id": "tbl:dwh.dim_customer", "max_hops": 5, "fixture_path": FIXTURE})
    assert res["found"] is True
    impacted_ids = {r["node_id"] for r in res["results"]}
    assert "tbl:dwh.fct_balances_daily" in impacted_ids
    assert "rpt:austrac_smr_queue" in impacted_ids
    assert "tbl:dwh.dim_customer" in res["citations"]




def test_trace_upstream_and_missing_node_abstention() -> None:
    up = trace_upstream({"node_id": "rpt:apra_liquidity_01", "max_hops": 5, "fixture_path": FIXTURE})
    assert up["found"] is True
    upstream_ids = {r["node_id"] for r in up["results"]}
    assert "tbl:raw.cbs_accounts" in upstream_ids


    missing = trace_upstream({"node_id": "tbl:payments.wire_swift_log", "fixture_path": FIXTURE})
    assert missing["found"] is False
    assert missing["citations"] == []




def test_check_freshness_flags_failed_and_stale_etls() -> None:
    res = check_freshness({"stale_hours": 24, "include_failed_etl": True, "fixture_path": FIXTURE})
    flagged_ids = {n["node_id"] for n in res["flagged_nodes"]}
    assert "tbl:raw.cbs_transactions" in flagged_ids
    assert "rpt:apra_liquidity_01" in flagged_ids
    assert res["flagged_count"] >= 6




def test_find_duplicate_columns_and_simulate_change() -> None:
    dups = find_duplicate_columns({"cluster": "customer_segment", "fixture_path": FIXTURE})
    assert dups["cluster_count"] == 1
    assert dups["clusters"][0]["canonical"] == "tbl:dwh.dim_customer.customer_segment_code"


    sim = simulate_column_change(
        {
            "table_id": "tbl:dwh.dim_customer",
            "column_name": "customer_segment_code",
            "change_type": "DROP",
            "max_hops": 5,
            "fixture_path": FIXTURE,
        }
    )
    assert sim["found"] is True
    assert sim["severity"] == "HIGH"
    assert sim["requires_hitl"] is True
    assert sim["related_duplicate_clusters"]




def test_run_agent_with_mock_bedrock_client() -> None:
    class FakeBedrockClient:
        def __init__(self) -> None:
            self.calls = 0


        def converse(self, **kwargs: Any) -> dict[str, Any]:
            self.calls += 1
            if self.calls == 1:
                return {
                    "output": {
                        "message": {
                            "role": "assistant",
                            "content": [
                                {
                                    "toolUse": {
                                        "toolUseId": "u1",
                                        "name": "trace_downstream",
                                        "input": {"node_id": "tbl:dwh.dim_customer", "max_hops": 3},
                                    }
                                }
                            ],
                        }
                    }
                }
            return {
                "output": {
                    "message": {
                        "role": "assistant",
                        "content": [
                            {
                                "text": "Downstream of tbl:dwh.dim_customer includes tbl:dwh.fct_balances_daily."
                            }
                        ],
                    }
                }
            }


    out = run_agent(
        prompt="What is downstream of tbl:dwh.dim_customer?",
        role="analyst",
        model_id="fake-model",
        bedrock_client=FakeBedrockClient(),
    )
    assert out["allowed"] is True
    assert "tbl:dwh.dim_customer" in out["observed_nodes"]
    assert out["requires_hitl"] is True