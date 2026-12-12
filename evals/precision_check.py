"""Estimate prompt tokens offline or score selected retrieval results in isolation."""
import argparse
import asyncio
import json
import os
from pathlib import Path

from dotenv import load_dotenv


def select_samples(data, ids):
    if data.get("capture_version") != 2:
        raise ValueError("Use a full version-2 capture.")
    rows = data["rag_samples"]
    if ids:
        unknown = set(ids) - {str(row["id"]) for row in rows}
        if unknown:
            raise ValueError(f"Unknown sample IDs: {sorted(unknown)}")
        rows = [row for row in rows if str(row["id"]) in ids]
    if not rows or any(row.get("pipeline_status") == "error" or not row.get("actual_contexts")
                       or not row.get("actual_response") for row in rows):
        raise ValueError("Select completed rows with actual retrieval evidence.")
    return rows


def estimate(rows):
    import tiktoken
    from ragas.metrics.collections.context_precision.util import ContextPrecisionInput, ContextPrecisionPrompt

    encoding = tiktoken.get_encoding("o200k_base")
    standard, compact = ContextPrecisionPrompt(), ContextPrecisionPrompt()
    compact.examples = []
    counts = {"standard": 0, "compact": 0, "chunks": 0}
    for row in rows:
        for context in row["actual_contexts"]:
            item = ContextPrecisionInput(question=row["question"], answer=row["reference"], context=context)
            for name, prompt in (("standard", standard), ("compact", compact)):
                counts[name] += len(encoding.encode_ordinary(prompt.to_string(item)))
            counts["chunks"] += 1
    return counts


async def score(rows, compact):
    from evals.metrics import ContextPrecision, StructuredJudge, JUDGE_MODEL, GROQ_BASE_URL, _batched_score

    judge = StructuredJudge(JUDGE_MODEL, os.environ["JUDGE_GROQ"], GROQ_BASE_URL)
    try:
        metric = ContextPrecision(llm=judge)
        label = "Context Precision"
        if compact:
            metric.prompt.examples = []
            label = "Context Precision (no examples v1)"
        inputs = [dict(user_input=r["question"], reference=r["reference"],
                       retrieved_contexts=r["actual_contexts"]) for r in rows]
        scores = await _batched_score(metric, inputs, rows, print, label)
        return {"metric": label, "judge": JUDGE_MODEL, "rows": [
            {"id": row["id"], "score": None if result.error else result.value, "error": result.error}
            for row, result in zip(rows, scores, strict=True)]}
    finally:
        await judge.client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--score", choices=["standard", "compact"], help="Use Groq. Default only estimates tokens.")
    args = parser.parse_args()
    load_dotenv()
    os.environ.update(RAGAS_DO_NOT_TRACK="true", LOGFIRE_SEND_TO_LOGFIRE="false",
                      LANGCHAIN_TRACING_V2="false", LANGCHAIN_TRACING="false", LANGSMITH_TRACING="false")
    rows = select_samples(json.loads(args.capture.read_text(encoding="utf-8")), args.ids)
    from evals._compat import ensure_ragas_vertex_imports
    ensure_ragas_vertex_imports()
    if not args.score:
        print("Estimated Context Precision user-prompt tokens (excluding system, tools and outputs)")
        print(json.dumps(estimate(rows)))
        return
    from evals.pipeline import save_results
    from evals.scoring import JudgeUnavailableError
    try:
        report = asyncio.run(score(rows, args.score == "compact"))
    except JudgeUnavailableError as exc:
        raise SystemExit(str(exc)) from None
    import hashlib
    selection = hashlib.sha256(json.dumps([r["id"] for r in rows]).encode()).hexdigest()[:12]
    output = Path(__file__).parent / "results" / f"{args.capture.stem}-precision-{args.score}-{selection}.json"
    save_results(report, output)
    print(output)


if __name__ == "__main__":
    main()
