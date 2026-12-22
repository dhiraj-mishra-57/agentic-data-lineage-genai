from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from src.guardrails.bedrock_guardrails import BedrockGuardrailsClient
from src.guardrails.custom_guardrails import CustomGuardrails, GuardrailDecision

ToolFn = Callable[[dict[str, Any]], dict[str, Any]]


@dataclass
class AuditEvent:
    stage: str
    detail: dict[str, Any]
    timestamp_ms: int = field(default_factory=lambda: int(time.time() * 1000))


@dataclass
class MiddlewareSession:
    caller_role: str
    allowed_tools: set[str]
    observed_node_ids: set[str] = field(default_factory=set)
    observed_tags: set[str] = field(default_factory=set)
    audit_log: list[AuditEvent] = field(default_factory=list)


class MiddlewarePipeline:
    def __init__(
        self,
        config: dict[str, Any],
        tools: dict[str, ToolFn],
        bedrock_guardrails: BedrockGuardrailsClient | None = None,
    ) -> None:
        self.config = config
        self.tools = tools
        self.custom = CustomGuardrails(config)
        self.bedrock = bedrock_guardrails or BedrockGuardrailsClient(config)
        self.audit_stdout = bool(config.get("middleware", {}).get("audit_stdout", True))

    def _record(self, session: MiddlewareSession, stage: str, detail: dict[str, Any]) -> None:
        event = AuditEvent(stage=stage, detail=detail)
        session.audit_log.append(event)
        if self.audit_stdout:
            print(json.dumps({"ts_ms": event.timestamp_ms, "role": session.caller_role, "stage": stage, **detail}))

    def pre_llm(self, session: MiddlewareSession, prompt: str) -> tuple[bool, str, list[str]]:
        custom_res: GuardrailDecision = self.custom.check_input(prompt)
        if not custom_res.allowed:
            self._record(session, "pre_llm_blocked", {"reasons": custom_res.reasons})
            return False, "Request blocked by custom lineage guardrails.", custom_res.reasons

        text = custom_res.redacted_text or prompt
        bg_res = self.bedrock.apply(text, source="INPUT")
        if bg_res.action == "GUARDRAIL_INTERVENED":
            self._record(session, "bedrock_input_intervened", {"assessments": bg_res.assessments})
            return False, bg_res.text, ["Blocked by Bedrock Guardrail (INPUT)."]

        self._record(session, "pre_llm_ok", {"bedrock_action": bg_res.action})
        return True, bg_res.text, []

    def invoke_tool(self, session: MiddlewareSession, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        if tool_name not in session.allowed_tools or tool_name not in self.tools:
            self._record(session, "tool_denied", {"tool": tool_name, "reason": "not_in_allowlist"})
            return {"error": f"Tool '{tool_name}' is not permitted for role '{session.caller_role}'."}


        arg_check = self.custom.check_tool_args(tool_name, args)
        if not arg_check.allowed:
            self._record(session, "tool_rejected", {"tool": tool_name, "reasons": arg_check.reasons})
            return {"error": "; ".join(arg_check.reasons)}


        start = time.perf_counter()
        raw_result = self.tools[tool_name](args)
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)


        role_tags_cfg = self.config.get("middleware", {}).get("role_allowed_tags")
        masked_result = self.custom.mask_tool_payload(session.caller_role, raw_result, role_tags_cfg)


        # Harvest citations/tags from raw_result for HITL/grounding, while returning masked_result to LLM
        self._harvest_observations(session, raw_result)
        self._record(
            session,
            "tool_ok",
            {
                "tool": tool_name,
                "elapsed_ms": elapsed_ms,
                "citations_count": len(raw_result.get("citations", [])) if isinstance(raw_result, dict) else 0,
            },
        )
        return masked_result

    def post_llm(self, session: MiddlewareSession, draft_response: str) -> dict[str, Any]:
        custom_res = self.custom.check_output(
            response_text=draft_response,
            observed_node_ids=session.observed_node_ids,
            observed_tags=session.observed_tags,
        )
        candidate_text = custom_res.redacted_text or draft_response

        bg_res = self.bedrock.apply(candidate_text, source="OUTPUT")
        bedrock_blocked = bg_res.action == "GUARDRAIL_INTERVENED"
        final_text = bg_res.text if bedrock_blocked else candidate_text

        allowed = custom_res.allowed and not bedrock_blocked
        if not allowed:
            final_text = (
                "I cannot finalize this lineage response because grounding or guardrail checks failed. "
                "Please re-run against verified graph tools or escalate to a data steward."
            )

        self._record(
            session,
            "post_llm_complete",
            {
                "allowed": allowed,
                "custom_reasons": custom_res.reasons,
                "bedrock_action": bg_res.action,
                "requires_hitl": custom_res.requires_hitl,
                "hitl_reasons": custom_res.hitl_reasons,
            },
        )
        return {
            "allowed": allowed,
            "response": final_text,
            "requires_hitl": custom_res.requires_hitl,
            "hitl_reasons": custom_res.hitl_reasons,
            "reasons": custom_res.reasons,
        }

    @staticmethod
    def _harvest_observations(session: MiddlewareSession, payload: Any) -> None:
        if not isinstance(payload, dict):
            return


        citations = payload.get("citations")
        if isinstance(citations, list):
            session.observed_node_ids.update(str(c) for c in citations if isinstance(c, str))


        for key in ("source", "canonical", "node_id"):
            val = payload.get(key)
            if isinstance(val, str) and ":" in val:
                session.observed_node_ids.add(val)


        tags = payload.get("tags")
        if isinstance(tags, list):
            session.observed_tags.update(str(t) for t in tags if isinstance(t, str))