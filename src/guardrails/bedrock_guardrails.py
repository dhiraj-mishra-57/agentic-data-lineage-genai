from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import boto3
from botocore.exceptions import BotoCoreError, ClientError

GuardrailSource = Literal["INPUT", "OUTPUT"]


@dataclass
class BedrockGuardrailResult:
    enabled: bool
    action: str  # NONE | GUARDRAIL_INTERVENED | SKIPPED | ERROR
    text: str
    assessments: list[dict[str, Any]]


class BedrockGuardrailsClient:
    def __init__(self, config: dict[str, Any], region_name: str | None = None) -> None:
        bg = config.get("bedrock_guardrail", {})
        self.enabled: bool = bool(bg.get("enabled", False))
        self.guardrail_id: str = str(bg.get("guardrail_id", "")).strip()
        self.guardrail_version: str = str(bg.get("guardrail_version", "DRAFT")).strip()
        self.fail_closed: bool = bool(config.get("middleware", {}).get("fail_closed_on_policy_error", True))
        self._client = None
        if self.enabled:
            self._client = boto3.client("bedrock-runtime", region_name=region_name)

    def apply(self, text: str, source: GuardrailSource) -> BedrockGuardrailResult:
        if not self.enabled or not self.guardrail_id or self._client is None:
            return BedrockGuardrailResult(
                enabled=False,
                action="SKIPPED",
                text=text,
                assessments=[],
            )

        try:
            resp = self._client.apply_guardrail(
                guardrailIdentifier=self.guardrail_id,
                guardrailVersion=self.guardrail_version,
                source=source,
                content=[{"text": {"text": text}}],
            )
            action = resp.get("action", "NONE")
            outputs = resp.get("outputs", [])
            guarded_text = outputs[0]["text"] if outputs and "text" in outputs[0] else text
            return BedrockGuardrailResult(
                enabled=True,
                action=action,
                text=guarded_text,
                assessments=resp.get("assessments", []),
            )
        except (BotoCoreError, ClientError) as exc:
            if self.fail_closed:
                return BedrockGuardrailResult(
                    enabled=True,
                    action="GUARDRAIL_INTERVENED",
                    text=f"[BLOCKED: Bedrock guardrail error: {exc}]",
                    assessments=[],
                )
            return BedrockGuardrailResult(
                enabled=True,
                action="ERROR",
                text=text,
                assessments=[{"error": str(exc)}],
            )