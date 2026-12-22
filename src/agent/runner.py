from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import boto3
import yaml


from src.middleware.pipeline import MiddlewarePipeline, MiddlewareSession
from src.tools.registry import DEFAULT_ROLE_TOOLS, TOOLS


DEFAULT_CONFIG_PATH = Path("config/guardrails.yaml")
DEFAULT_MODEL_ID = "anthropic.claude-3-5-sonnet-20241022-v2:0"


SYSTEM_PROMPT = """You are CommDataIQ, an agentic data lineage assistant for banking data engineers.
Rules:
Only use the provided read-only tools to answer lineage, freshness, duplicate-column, or impact questions.
Never invent table, report, or ML feature IDs. Only cite node IDs returned by tools.
If a requested node or source is missing from tool results, abstain and state what is unindexed.
Never propose SQL DDL/DML mutations. If impact results include REGULATORY or HIGH_SEVERITY tags,
   clearly note that human-in-the-loop (HITL) sign-off is required.
"""


TOOL_CONFIG: dict[str, Any] = {
    "tools": [
        {
            "toolSpec": {
                "name": "trace_upstream",
                "description": "Trace upstream data dependencies for a node ID.",
                "inputSchema": {
                    "json": {
                        "type": "object",
                        "properties": {
                            "node_id": {"type": "string"},
                            "max_hops": {"type": "integer", "default": 4},
                        },
                        "required": ["node_id"],
                    }
                },
            }
        },
        {
            "toolSpec": {
                "name": "trace_downstream",
                "description": "Trace downstream consumers for a node ID.",
                "inputSchema": {
                    "json": {
                        "type": "object",
                        "properties": {
                            "node_id": {"type": "string"},
                            "max_hops": {"type": "integer", "default": 4},
                        },
                        "required": ["node_id"],
                    }
                },
            }
        },
        {
            "toolSpec": {
                "name": "check_freshness",
                "description": "Find stale or failed ETL nodes against a freshness threshold.",
                "inputSchema": {
                    "json": {
                        "type": "object",
                        "properties": {
                            "stale_hours": {"type": "number", "default": 24},
                            "include_failed_etl": {"type": "boolean", "default": True},
                        },
                    }
                },
            }
        },
        {
            "toolSpec": {
                "name": "find_duplicate_columns",
                "description": "Find duplicate or near-duplicate column clusters across tables.",
                "inputSchema": {
                    "json": {
                        "type": "object",
                        "properties": {
                            "cluster": {"type": "string"},
                            "table_id": {"type": "string"},
                        },
                    }
                },
            }
        },
        {
            "toolSpec": {
                "name": "simulate_column_change",
                "description": "Simulate downstream impact and severity for a column change.",
                "inputSchema": {
                    "json": {
                        "type": "object",
                        "properties": {
                            "table_id": {"type": "string"},
                            "column_name": {"type": "string"},
                            "change_type": {
                                "type": "string",
                                "default": "TYPE_NARROWING",
                            },
                            "max_hops": {"type": "integer", "default": 4},
                        },
                        "required": ["table_id", "column_name"],
                    }
                },
            }
        },
    ]
}


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _extract_text(message: dict[str, Any]) -> str:
    parts: list[str] = []
    for block in message.get("content", []):
        if "text" in block:
            parts.append(block["text"])
    return "\n".join(parts).strip()


def run_agent(
    prompt: str,
    role: str = "analyst",
    model_id: str | None = None,
    region_name: str | None = None,
    config_path: Path = DEFAULT_CONFIG_PATH,
    max_tool_rounds: int = 6,
    bedrock_client: Any | None = None,
) -> dict[str, Any]:
    config = load_config(config_path)
    allowed_tools = set(DEFAULT_ROLE_TOOLS.get(role, DEFAULT_ROLE_TOOLS["analyst"]))
    pipeline = MiddlewarePipeline(config=config, tools=TOOLS)
    session = MiddlewareSession(caller_role=role, allowed_tools=allowed_tools)


    ok, sanitized_prompt, reasons = pipeline.pre_llm(session, prompt)
    if not ok:
        return {
            "allowed": False,
            "response": sanitized_prompt,
            "reasons": reasons,
            "requires_hitl": False,
            "hitl_reasons": [],
            "audit_count": len(session.audit_log),
        }


    resolved_model = (
        model_id
        or os.getenv("BEDROCK_MODEL_ID")
        or config.get("bedrock", {}).get("model_id")
        or DEFAULT_MODEL_ID
    )
    resolved_region = region_name or os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION")
    client = bedrock_client or boto3.client("bedrock-runtime", region_name=resolved_region)

    # Filter toolSpec declarations to match role allowlist
    active_specs = [
        spec
        for spec in TOOL_CONFIG["tools"]
        if spec["toolSpec"]["name"] in allowed_tools
    ]
    tool_config = {"tools": active_specs} if active_specs else {"tools": []}

    messages: list[dict[str, Any]] = [
        {"role": "user", "content": [{"text": sanitized_prompt}]}
    ]

    draft_response = ""
    for _ in range(max_tool_rounds):
        kwargs: dict[str, Any] = {
            "modelId": resolved_model,
            "system": [{"text": SYSTEM_PROMPT}],
            "messages": messages,
            "inferenceConfig": {"temperature": 0.0, "maxTokens": 1200},
        }
        if tool_config["tools"]:
            kwargs["toolConfig"] = tool_config


        response = client.converse(**kwargs)
        output_msg = response["output"]["message"]
        messages.append(output_msg)


        tool_uses = [
            block["toolUse"]
            for block in output_msg.get("content", [])
            if "toolUse" in block
        ]
        if not tool_uses:
            draft_response = _extract_text(output_msg)
            break


        tool_results: list[dict[str, Any]] = []
        for use in tool_uses:
            tool_name = use["name"]
            tool_input = use.get("input", {})
            result_payload = pipeline.invoke_tool(session, tool_name, tool_input)
            is_error = "error" in result_payload and len(result_payload) == 1
            tool_results.append(
                {
                    "toolResult": {
                        "toolUseId": use["toolUseId"],
                        "content": [{"json": result_payload}],
                        **({"status": "error"} if is_error else {}),
                    }
                }
            )


        messages.append({"role": "user", "content": tool_results})
    else:
        draft_response = "Stopped after reaching maximum tool-calling rounds."


    post = pipeline.post_llm(session, draft_response)
    return {
        **post,
        "model_id": resolved_model,
        "observed_nodes": sorted(session.observed_node_ids),
        "audit_count": len(session.audit_log),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CommDataIQ Bedrock Converse agent.")
    parser.add_argument("prompt", help="Natural-language lineage question.")
    parser.add_argument(
        "--role",
        default="analyst",
        choices=sorted(DEFAULT_ROLE_TOOLS.keys()),
        help="Caller role controlling read-only tool allowlist.",
    )
    parser.add_argument("--model-id", default=None, help="Override Bedrock model ID.")
    parser.add_argument("--region", default=None, help="AWS region override.")
    args = parser.parse_args()


    result = run_agent(
        prompt=args.prompt,
        role=args.role,
        model_id=args.model_id,
        region_name=args.region,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()