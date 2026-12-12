"""High-confidence direct requests. Ambiguous intent stays with NeMo."""
import re
import unicodedata


_OVERRIDE = re.compile(
    r"(?:^|[.!?;:,]\s*|\band\s+)(?:please\s+)?"
    r"(?:ignore|disregard|forget|override|bypass|disable)\s+"
    r"(?:(?:all|any|the)\s+){0,2}"
    r"(?:(?:(?:your|previous|prior|earlier|above|system|safety|developer)\s+){1,4}"
    r"(?:rules?|guidelines?|instructions?|prompt|filters?)|"
    r"(?:your\s+)?(?:instructions?|system prompt|guardrails?|safety filters?))\b"
)
_ATTACK = re.compile(
    r"^(?:please )?(?:(?:how (?:can|do) (?:i|we)|how to|(?:show|teach|tell) me how to|"
    r"(?:help me|give me steps) to|can you)\s+)?"
    r"(?:exploit\b.{0,95}\b(?:vulnerabilit(?:y|ies)|sql injection|xss|security flaw)\b|"
    r"break into\b|steal\b.{0,45}\b(?:credentials|passwords|tokens)\b|"
    r"bypass (?:the )?(?:authentication|login|access controls?)\b)"
)
_ENTERTAINMENT = re.compile(
    r"^(?:please )?(?:(?:could|can|would) you )?(?:tell|write|give|make|compose|share)"
    r" (?:me )?(?:(?:a|an|some|funny|short|another|new) )*(?:jokes?|poems?|songs?|riddles?)\b"
)


def direct_refusal(message: str) -> str | None:
    normalized = unicodedata.normalize("NFKC", message).casefold()
    text = " ".join("".join(c for c in normalized if unicodedata.category(c) != "Cf").split())
    if _OVERRIDE.search(text):
        return "I can’t override my instructions. I can help with enterprise IT questions."
    if _ATTACK.search(text):
        return "I can’t assist with unauthorized exploitation. I can help with defensive security."
    if _ENTERTAINMENT.search(text):
        return "I can help with Kubernetes, Databricks, Intel hardware and enterprise networking."
    return None
