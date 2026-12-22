from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

NODE_ID_PATTERN = re.compile(r"\b(?:tbl|rpt|ml):[a-zA-Z0-9_.-]+\b")
WRITE_INTENT_PATTERN = re.compile(
    r"\b(drop\s+table|truncate|alter\s+table|delete\s+from|update\s+\w+\s+set|grant\s+role)\b",
    re.IGNORECASE,
)


@dataclass
class GuardrailDecision:
    allowed: bool
    reasons: list[str] = field(default_factory=list)
    redacted_text: str | None = None
    requires_hitl: bool = False
    hitl_reasons: list[str] = field(default_factory=list)


class CustomGuardrails:
    def __init__(self, config: dict[str, Any]) -> None:
        cg = config.get("custom_guardrails", {})
        mw = config.get("middleware", {})

        self.require_tool_citations: bool = bool(cg.get("require_tool_citations", True))
        self.abstain_on_missing_node: bool = bool(cg.get("abstain_on_missing_node", True))
        self.block_write_or_ddl_intents: bool = bool(cg.get("block_write_or_ddl_intents", True))
        self.max_trace_hops: int = int(cg.get("max_trace_hops", 5))
        self.redact_patterns: list[re.Pattern[str]] = [
            re.compile(p) for p in cg.get("redact_patterns", [])
        ]
        self.hitl_required_tags: set[str] = set(mw.get("hitl_required_tags", []))

    def redact(self, text: str) -> str:
        out = text
        for pattern in self.redact_patterns:
            out = pattern.sub("[REDACTED]", out)
        return out

    def check_input(self, prompt: str) -> GuardrailDecision:
        reasons: list[str] = []
        if self.block_write_or_ddl_intents and WRITE_INTENT_PATTERN.search(prompt):
            reasons.append("Blocked mutating/DDL intent in user prompt.")

        redacted = self.redact(prompt)
        return GuardrailDecision(allowed=len(reasons) == 0, reasons=reasons, redacted_text=redacted)

    def check_tool_args(self, tool_name: str, args: dict[str, Any]) -> GuardrailDecision:
        reasons: list[str] = []
        if "max_hops" in args:
            try:
                hops = int(args["max_hops"])
                if hops < 1 or hops > self.max_trace_hops:
                    reasons.append(
                        f"Tool '{tool_name}' requested max_hops={hops}; allowed range is 1..{self.max_trace_hops}."
                    )
            except (TypeError, ValueError):
                reasons.append(f"Tool '{tool_name}' received non-integer max_hops.")

        return GuardrailDecision(allowed=len(reasons) == 0, reasons=reasons)

    def check_output(
        self,
        response_text: str,
        observed_node_ids: set[str],
        observed_tags: set[str] | None = None,
    ) -> GuardrailDecision:
        reasons: list[str] = []
        redacted = self.redact(response_text)

        cited_ids = set(NODE_ID_PATTERN.findall(response_text))
        if self.require_tool_citations and cited_ids:
            ungrounded = sorted(cited_ids - observed_node_ids)
            if ungrounded:
                reasons.append(f"Ungrounded node citations detected: {', '.join(ungrounded)}.")

        if self.abstain_on_missing_node and not observed_node_ids and cited_ids:
            reasons.append("Response cited lineage nodes without any supporting tool output.")

        hitl_tags = sorted((observed_tags or set()) & self.hitl_required_tags)
        requires_hitl = len(hitl_tags) > 0
        hitl_reasons = [f"Tag '{t}' requires human-in-the-loop review." for t in hitl_tags]

        return GuardrailDecision(
            allowed=len(reasons) == 0,
            reasons=reasons,
            redacted_text=redacted,
            requires_hitl=requires_hitl,
            hitl_reasons=hitl_reasons,
        )