"""Replay saved development contexts. No live calls without --pilot."""
import argparse
import asyncio
import csv
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "evals/results"
PRECISION = (2, 11, 14)
CORRECTNESS = (7, 13, 14, 11)


def prepare(path):
    from app.services.retrieval.ranking_service import prioritize_field_evidence

    capture = json.loads(path.read_text(encoding="utf-8-sig"))
    with (ROOT / "benchmarks/scores.csv").open(encoding="utf-8-sig") as f:
        old = {int(r["id"]): r for r in csv.DictReader(f)}
    rows = capture["rag_samples"]
    if capture.get("capture_version") != 2 or len(rows) != 15 or len(old) != 15:
        raise ValueError("Use the original 15-question v2 development capture.")
    dev = json.loads((ROOT / "evals/golden_dataset.json").read_text(encoding="utf-8-sig"))
    by_id = {x["id"]: x for x in dev["rag_samples"]}
    selected = {}
    for row in rows:
        i = row["id"]
        if (i in selected or row["question"] != old[i]["question"]
                or row["reference"] != by_id[i]["reference"] or not row["actual_response"]):
            raise ValueError("Baseline mismatch")
        docs = row["actual_contexts"]
        if len(docs) != 5 or not all(t.startswith("CONTENT: ") for t in docs):
            raise ValueError("Expected five original passages with CONTENT prefixes.")
        raw = [t.removeprefix("CONTENT: ") for t in docs]
        new = prioritize_field_evidence(row["question"], raw)
        if sorted(raw) != sorted(new):
            raise ValueError("Replay must preserve evidence.")
        if raw != new:
            print(f"Q{i} passage order (old ranks):", [raw.index(t)+1 for t in new])
        selected[i] = dict(row, actual_contexts=["CONTENT: " + t for t in new])
    return selected, old


def answer(row, folder, generate):
    # Ignore cached answers when the prompt, model config, or evidence changes.
    key = hashlib.sha256(json.dumps([row["question"], row["actual_contexts"]]).encode())
    for src in ("app/agents/nodes/responder.py", "app/gateway/client.py"):
        key.update((ROOT / src).read_bytes())
    path = folder / (key.hexdigest() + ".json")
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["answer"]
    q = row["question"]
    result = generate(dict(current_query=q, documents=row["actual_contexts"], plan=[],
                           messages=[{"role": "user", "content": q}]))
    value = result["final_answer"]
    if not value.strip():
        raise ValueError("Empty response")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"id": row["id"], "answer": value}), encoding="utf-8")
    tmp.replace(path)
    return value


def select_cases(rows, ids):
    if not ids or len(set(ids)) != len(ids) or not set(ids).issubset(rows):
        raise ValueError("Choose distinct IDs from the development capture.")
    return tuple(ids)


async def pilot(rows, old, focus=None):
    ids_to_score = CORRECTNESS if focus is None else select_cases(rows, focus)
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    os.environ.update(LANGSMITH_TRACING="false", LOGFIRE_SEND_TO_LOGFIRE="false",
                      RAGAS_DO_NOT_TRACK="true", LITELLM_LOCAL_MODEL_COST_MAP="True")
    from evals import metrics as m
    from evals.budget import JudgeBudget, LIMIT, CONTEXT, INPUT, OUTPUT
    from evals.benchmark import STANDARD_MODEL, metric_inputs
    from app.agents.nodes.responder import generate_node

    ledger = RESULTS / "fast-budget.sqlite3"
    if not ledger.exists() or m.JUDGE_MODEL != STANDARD_MODEL:
        raise RuntimeError("Expected existing budget ledger and original 120B judge.")
    if not os.getenv("GEMINI_API_KEY") or not os.getenv("JUDGE_GROQ"):
        raise RuntimeError("Missing Gemini or Groq credentials.")
    budget = JudgeBudget(ledger)
    used = budget.estimated_usd
    if used < 0.1230797 or LIMIT > 200_000_000:
        raise RuntimeError("Unexpected ledger or budget. Check billing first.")
    reservation = CONTEXT * INPUT + int(os.getenv("JUDGE_MAX_COMPLETION_TOKENS", "4096")) * OUTPUT
    if used * 1e9 + reservation > LIMIT:
        raise RuntimeError("Insufficient local Groq reservation. Do not reset the ledger.")
    print(f"Groq estimate already used/reserved {used:.5f} USD. Gemini billed separately.")
    folder = RESULTS / "dev-replay"
    folder.mkdir(exist_ok=True)
    judge, embeddings = m._build_judge()
    judge.budget, judge.delay = budget, 1.0
    try:
        for label, ids, metric in [
            ("Context Precision", PRECISION, m.ContextPrecision(llm=judge)),
            ("Answer Correctness", ids_to_score, m.AnswerCorrectness(llm=judge, embeddings=embeddings)),
            ("Faithfulness", ids_to_score, m.Faithfulness(llm=judge)),
        ]:
            if label == "Context Precision" and focus is not None:
                continue  # Same frozen retrieval inputs as the previous replay.
            batch = [rows[i] for i in ids]
            if label == "Answer Correctness":
                for row in batch:
                    row["actual_response"] = answer(row, folder, generate_node)
                    print("Candidate Q", row["id"], row["actual_response"], flush=True)
            scores = await m._batched_score(metric, metric_inputs(label, batch), batch,
                                            print, label, cooldown=0)
            field = label.lower().replace(" ", "_")
            if all(not score.error for score in scores):
                before = sum(float(old[i][field]) for i in ids) / len(ids)
                after = sum(score.value for score in scores) / len(scores)
                print(f"{label} ({len(ids)} cases, original baseline): {before:.3f} -> {after:.3f}")
            for i, score in zip(ids, scores, strict=True):
                value = "missing" if score.error else f"{score.value:.3f}"
                print(f"Q{i} {label}: {old[i][field]} -> {value}", flush=True)
    finally:
        await judge.client.close()
        print(f"Groq estimate including reservations {budget.estimated_usd:.5f} USD")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--pilot", action="store_true", help="Use Gemini and Groq with the existing ledger.")
    parser.add_argument("--focus", nargs="+", type=int,
                        help="Only correctness and faithfulness for these development IDs.")
    args = parser.parse_args()
    rows, old = prepare(args.capture)
    print("Fixed passages, original queries. This is not an end-to-end evaluation.")
    if args.focus:
        print("Answer replay IDs:", select_cases(rows, args.focus))
    if args.pilot:
        asyncio.run(pilot(rows, old, args.focus))
    else:
        print("Offline only. No generation or scoring.")
