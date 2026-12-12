from typing import Literal
import logfire
from nemoguardrails import RailsConfig, LLMRails

from app.gateway import get_langchain_llm
from app.guardrails.colang_rules import COLANG_CONTENT, YAML_CONTENT, RAIL_INDICATORS, REFUSAL_INDICATORS
from app.guardrails.policy import direct_refusal


_rails: LLMRails | None = None


def initialize_rails() -> None:
    """
    Build the NeMo LLMRails singleton at app startup using the LiteLLM gateway.
    """
    global _rails

    guard_llm = get_langchain_llm(feature="guardrails", temperature=0)

    config = RailsConfig.from_content(
        colang_content=COLANG_CONTENT,
        yaml_content=YAML_CONTENT
    )

    _rails = LLMRails(config, llm=guard_llm)
    logfire.info("🛡️ NeMo Guardrails initialised via LiteLLM gateway.")


async def guard(message: str) -> tuple[Literal["block", "dialog", "pass"], str | None]:
    """
    Run a user message through the NeMo rails gate.
    """
    refusal = direct_refusal(message)
    if refusal:
        return "block", refusal
    if _rails is None:
        raise RuntimeError("Guardrails not initialized")

    with logfire.span("🛡️ Guardrails Check"):
        result = await _rails.generate_async(messages=[{"role": "user", "content": message}])

        content = result.get("content") if isinstance(result, dict) else result
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("Guardrails returned no decision")
        normalized = content.casefold().replace("’", "'")
        if any(indicator.casefold() in normalized for indicator in REFUSAL_INDICATORS):
            return "block", content
        if any(indicator.casefold() in normalized for indicator in RAIL_INDICATORS):
            return "dialog", content
        return "pass", None
