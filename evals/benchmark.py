"""Shared score inputs and read-only progress checks. No model imports or API calls."""
import os
from importlib.metadata import version
from pathlib import Path

from evals.scoring import PROTOCOL, cached_score

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
STANDARD_MODEL = "openai/gpt-oss-120b"
CHECKPOINTS = Path(__file__).parent / "results" / "checkpoints"
FIELDS = {
    "Faithfulness": ("user_input", "response", "retrieved_contexts"),
    "Answer Relevancy": ("user_input", "response"),
    "Context Precision": ("user_input", "reference", "retrieved_contexts"),
    "Context Recall": ("user_input", "reference", "retrieved_contexts"),
    "Answer Correctness": ("user_input", "response", "reference"),
}


def settings(model):
    return {
        "model": model, "endpoint": GROQ_BASE_URL,
        "max_completion_tokens": int(os.getenv("JUDGE_MAX_COMPLETION_TOKENS", "4096")),
        "mode": "strict_json_schema", "temperature": 0, "max_retries": 2,
        "ragas": version("ragas"), "instructor": version("instructor"),
        "implementation": PROTOCOL,
    }


def metric_inputs(label, samples):
    inputs = []
    for row in samples:
        if row.get("pipeline_status") == "error" or not (row.get("actual_response") or "").strip():
            inputs.append(None)
            continue
        data = dict(user_input=row["question"], response=row["actual_response"],
                    retrieved_contexts=row.get("actual_contexts") or [])
        if "reference" in FIELDS[label]:
            data["reference"] = row["reference"]
        inputs.append({field: data[field] for field in FIELDS[label]})
    return inputs


def tool_correctness(sample):
    if sample.get("pipeline_status") == "error":
        return None
    called = set(sample.get("actual_tools_called") or [])
    expected = set(sample.get("expected_tools") or [])
    union = called | expected
    return len(called & expected) / len(union) if union else 1.0


def progress(data, model=STANDARD_MODEL, directory=CHECKPOINTS):
    if data.get("capture_version") != 2:
        raise ValueError("Expected a version-2 capture")
    config = settings(model)
    samples = data["rag_samples"]
    result = {}
    for label in [*FIELDS, "Tool Correctness (local)"]:
        values = []
        pending = []
        if label in FIELDS:
            scores = [cached_score(directory, label, config, payload) if payload else None
                      for payload in metric_inputs(label, samples)]
        else:
            scores = [tool_correctness(row) for row in samples]
        for row, value in zip(samples, scores, strict=True):
            if value is None:
                pending.append(row["id"])
            else:
                values.append(value)
        result[label] = dict(scored=len(values), total=len(samples), pending=pending,
                             mean=round(sum(values)/len(values), 4) if values else None)
    return result
