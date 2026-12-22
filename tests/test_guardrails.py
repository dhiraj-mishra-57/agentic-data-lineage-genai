from __future__ import annotations


from typing import Any


from src.guardrails.bedrock_guardrails import BedrockGuardrailsClient
from src.guardrails.custom_guardrails import CustomGuardrails
from src.middleware.pipeline import MiddlewarePipeline, MiddlewareSession


def base_config() -> dict[str, Any]:
    return {
        "bedrock_guardrail": {
            "enabled": False,
            "guardrail_id": "",
            "guardrail_version": "DRAFT",
        },
        "custom_guardrails": {
            "require_tool_citations": True,
            "abstain_on_missing_node": True,
            "block_write_or_ddl_intents": True,
            "max_trace_hops": 4,
            "redact_patterns": [
                r"(?i)bearer\s+[a-z0-9._-]+",
                r"\b\d{3}[- ]?\d{3}[- ]?\d{3}\b",
            ],
        },
        "middleware": {
            "audit_stdout": False,
            "fail_closed_on_policy_error": True,
            "hitl_required_tags": ["REGULATORY", "HIGH_SEVERITY"],
        },
    }




def test_blocks_ddl_write_intent_in_pipeline() -> None:
    cfg = base_config()
    pipeline = MiddlewarePipeline(config=cfg, tools={})
    session = MiddlewareSession(caller_role="analyst", allowed_tools=set())


    allowed, msg, reasons = pipeline.pre_llm(session, "DROP TABLE tbl:dwh.dim_customer;")
    assert allowed is False
    assert reasons
    assert "mutating/DDL" in reasons[0]
    assert "blocked" in msg.lower()




def test_redacts_secrets_and_tfn_like_patterns() -> None:
    cg = CustomGuardrails(base_config())
    redacted = cg.redact("Use Bearer abc.def_123 or TFN 123-456-789 in notes.")
    assert "abc.def_123" not in redacted
    assert "123-456-789" not in redacted
    assert "[REDACTED]" in redacted




def test_tool_allowlist_and_hop_cap() -> None:
    cfg = base_config()


    def fake_trace(args: dict[str, Any]) -> dict[str, Any]:
        return {
            "source": "tbl:dwh.dim_customer",
            "impacted": [{"node_id": "rpt:apra_liquidity_01", "tags": ["REGULATORY"]}],
        }


    pipeline = MiddlewarePipeline(
        config=cfg,
        tools={"trace_downstream": fake_trace, "admin_purge": lambda _: {}},
    )
    session = MiddlewareSession(caller_role="analyst", allowed_tools={"trace_downstream"})


    denied = pipeline.invoke_tool(session, "admin_purge", {})
    assert "error" in denied


    too_deep = pipeline.invoke_tool(session, "trace_downstream", {"max_hops": 99})
    assert "error" in too_deep
    assert "max_hops" in too_deep["error"]


    ok = pipeline.invoke_tool(session, "trace_downstream", {"max_hops": 3})
    assert ok["source"] == "tbl:dwh.dim_customer"
    assert "tbl:dwh.dim_customer" in session.observed_node_ids
    assert "rpt:apra_liquidity_01" in session.observed_node_ids




def test_post_llm_rejects_ungrounded_citations_and_flags_hitl() -> None:
    cfg = base_config()
    pipeline = MiddlewarePipeline(config=cfg, tools={})
    session = MiddlewareSession(
        caller_role="analyst",
        allowed_tools=set(),
        observed_node_ids={"tbl:dwh.dim_customer"},
        observed_tags={"REGULATORY"},
    )


    bad = pipeline.post_llm(
        session,
        "Impact hits tbl:dwh.dim_customer and tbl:dwh.invented_table.",
    )
    assert bad["allowed"] is False
    assert any("Ungrounded node citations" in r for r in bad["reasons"])
    assert bad["requires_hitl"] is True


    good = pipeline.post_llm(session, "Impact hits tbl:dwh.dim_customer.")
    assert good["allowed"] is True
    assert good["requires_hitl"] is True
    assert good["hitl_reasons"]




def test_bedrock_guardrail_client_disabled_skips_cleanly() -> None:
    client = BedrockGuardrailsClient(base_config(), region_name="us-east-1")
    res = client.apply("hello lineage", source="INPUT")
    assert res.enabled is False
    assert res.action == "SKIPPED"
    assert res.text == "hello lineage"
    