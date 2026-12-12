"""Full-evidence evaluation with explicit failure coverage and resumable scores."""


import os
from pathlib import Path
from evals.benchmark import (
    CHECKPOINTS, GROQ_BASE_URL, STANDARD_MODEL, metric_inputs, settings, tool_correctness,
)
from evals.scoring import score_samples
import asyncio
import logfire
import pandas as pd
from openai import AsyncOpenAI


from evals._compat import ensure_ragas_vertex_imports

ensure_ragas_vertex_imports()

from evals.judge import StructuredJudge
from ragas.embeddings import HuggingFaceEmbeddings
from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    AnswerCorrectness,
)

JUDGE_MODEL = os.getenv("JUDGE_MODEL", STANDARD_MODEL)
COOLDOWN_STANDARD = 62
COOLDOWN_MINI = 40  # Sample spacing; actual limits depend on model/account.



def _build_judge():
    api_key = os.getenv("JUDGE_GROQ")
    if not api_key:
        raise ValueError("Set JUDGE_GROQ in .env for evaluation.")
    llm = StructuredJudge(JUDGE_MODEL, api_key, GROQ_BASE_URL)
    embeddings = HuggingFaceEmbeddings(
        model="sentence-transformers/all-MiniLM-L6-v2",
        use_api=False,
    )
    return llm, embeddings

def _prep_samples(golden_dataset: dict) -> list:
    """Never substitute references for retrieved evidence or truncate answers."""
    return [{**s, "actual_contexts": list(s.get("actual_contexts") or [])}
            for s in golden_dataset["rag_samples"]]



def _score_df(metric_key: str, samples: list, scores) -> pd.DataFrame:
    return pd.DataFrame([
        {"question": s["question"], metric_key: round(float(r.value), 3),
         "status": "error" if r.error else "ok", "error": r.error}
        for s, r in zip(samples, scores)
    ])


async def _batched_score(metric, inputs: list, samples: list, status_cb=None, label: str = "",
                         *, cooldown=COOLDOWN_MINI, defer_index=None) -> list:
    # Keep missing/API-failed rows in the denominator but never send them to the judge.
    inputs = [None if not (s.get("actual_response") or "").strip() or s.get("pipeline_status") == "error"
              else payload for s, payload in zip(samples, inputs)]
    return await score_samples(
        metric, inputs, label=label, settings=settings(JUDGE_MODEL),
        directory=CHECKPOINTS,
        cooldown=cooldown, status_cb=status_cb, defer_index=defer_index,
    )

async def run_all_metrics(golden_dataset: dict, status_cb=None, *, usage=None, budget=None,
                          defer_precision_id=None) -> dict:
    """
    Runs all 6 experiments. Returns dict keyed by metric name → DataFrame.
    status_cb(message: str) is called for live UI updates.
    """
    if golden_dataset.get("capture_version") != 2:
        raise ValueError("Old captures contain truncated answers. Run Step 2 once with the updated backend before scoring.")
    # Verify model visibility before loading embeddings or starting metric calls.
    async with AsyncOpenAI(
        api_key=os.getenv("JUDGE_GROQ") or "missing",
        base_url=GROQ_BASE_URL, timeout=20, max_retries=0,
    ) as client:
        if not os.getenv("JUDGE_GROQ"):
            raise ValueError("Set JUDGE_GROQ in .env for evaluation.")
        available = {model.id for model in (await client.models.list()).data}
        if JUDGE_MODEL not in available:
            raise ValueError(
                f"Judge model {JUDGE_MODEL!r} is unavailable. Set JUDGE_MODEL in .env "
                f"to an accessible chat model. Available IDs: {', '.join(sorted(available))}"
            )
    if status_cb:
        status_cb(f"Evaluation judge: {JUDGE_MODEL}")
    judge_llm, ragas_embeddings = _build_judge()
    if budget is not None:
        judge_llm.budget = budget
        judge_llm.delay = 1.0
    try:
        return await _run_experiments(golden_dataset, status_cb, judge_llm, ragas_embeddings,
                                      defer_precision_id=defer_precision_id)
    finally:
        if usage is not None:
            for field, count in judge_llm.usage.items():
                usage[field] = usage.get(field, 0) + count
        await judge_llm.client.close()


async def _run_experiments(golden_dataset, status_cb, judge_llm, ragas_embeddings, *,
                           defer_precision_id=None):
    samples = _prep_samples(golden_dataset)

    if not samples:
        raise ValueError("No samples with actual_response found. Run Phase 1 first.")

    results = {}

    experiments = [
        ("Faithfulness", Faithfulness, False),
        ("Answer Relevancy", AnswerRelevancy, True),
        ("Context Precision", ContextPrecision, False),
        ("Context Recall", ContextRecall, False),
        ("Answer Correctness", AnswerCorrectness, True),
    ]
    deferred = None
    if defer_precision_id is not None:
        deferred = [str(s["id"]) for s in samples].index(str(defer_precision_id))
        experiments.sort(key=lambda item: item[0] == "Context Precision")
    for number, (label, metric_cls, needs_embeddings) in enumerate(experiments, 1):
        if status_cb:
            status_cb(f"Exp {number}/6 - {label} ({len(samples)} samples)")
        kwargs = {"embeddings": ragas_embeddings} if needs_embeddings else {}
        metric = metric_cls(llm=judge_llm, **kwargs)
        start_calls = judge_llm.usage["requests"]
        with logfire.span("Eval metric", metric=label):
            scores = await _batched_score(metric, metric_inputs(label, samples), samples, status_cb, label,
                                          cooldown=0 if judge_llm.budget is not None else COOLDOWN_MINI,
                                          defer_index=deferred if label == "Context Precision" else None)
            key = label.lower().replace(" ", "_")
            results[key] = _score_df(key, samples, scores)
            save_metric(golden_dataset, key, results[key])
        # Fully restored experiments consume no rate budget. Tool scoring is local.
        if judge_llm.budget is None and number < len(experiments) and judge_llm.usage["requests"] > start_calls:
            if status_cb:
                status_cb(f"{COOLDOWN_STANDARD}s cooldown after {label}")
            await asyncio.sleep(COOLDOWN_STANDARD)

    if status_cb:
        status_cb("Exp 6/6 - Tool Correctness (local)")
    tool_rows = []
    for s in samples:
        score = tool_correctness(s)
        tool_rows.append({
            "question": s["question"],
            "tool_correctness": round(score, 3) if score is not None else float("nan"),
            "status": "error" if score is None else "ok",
            "error": "pipeline_error" if score is None else "",
        })
    df = pd.DataFrame(tool_rows)
    results["tool_correctness"] = df
    save_metric(golden_dataset, "tool_correctness", df)
    logfire.info("🧪 Tool Correctness done", avg=round(df["tool_correctness"].mean(), 3))

    if status_cb:
        status_cb("Finished scoring. Check coverage for missing scores.")
    return results


def save_metric(dataset, name, frame):
    run_id = dataset.get("run_id", "unknown")
    if not run_id.isalnum():
        raise ValueError("Invalid capture run ID")
    folder = Path(__file__).parent / "results" / run_id
    folder.mkdir(parents=True, exist_ok=True)
    frame.to_csv(folder / (name + ".csv"), index=False, encoding="utf-8")
