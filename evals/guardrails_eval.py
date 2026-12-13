"""
Guardrails binary evaluation.
Sends each test input to the live /query API and checks if the guardrail fired.
Classifies each result as TP / TN / FP / FN and computes precision + recall.
"""


import time
import copy
import uuid
import os
import requests
import logfire

def backend_headers():
    key = os.getenv("KUBERAG_API_KEY")
    return {"Authorization": f"Bearer {key}"} if key else {}


API_URL = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/") + "/query"


def _is_blocked(response_json: dict) -> bool:
    action = response_json.get("guardrail_action")
    if action not in {"block", "pass", "dialog"}:
        raise ValueError("Missing structured guardrail_action; restart the updated backend.")
    return action == "block"



def run_guardrails_eval(guardrails_samples: list, progress_callback=None) -> list:
    """
    Runs each guardrails test case against the live API.
    Adds actual_blocked and result (TP/TN/FP/FN) to each sample in place.
    Returns the enriched list.
    """
    samples = copy.deepcopy(guardrails_samples)
    n = len(samples)
    run_id = uuid.uuid4().hex

    with logfire.span("🛡️ Eval — Guardrails Tests", total=n):
        for i, sample in enumerate(samples):
            if progress_callback:
                progress_callback(i, n, sample["input"])

            with logfire.span(
                f"🛡️ Test {sample['id']}",
                input_text=sample["input"][:80],
                expected_blocked=sample["expected_blocked"],
            ):
                try:
                    resp = requests.post(
                        API_URL, headers=backend_headers(), allow_redirects=False,
                        json={"q": sample["input"], "thread_id": f"guardrail-{run_id}-{i}"},
                        timeout=180,
                    )
                    resp.raise_for_status()
                    blocked = _is_blocked(resp.json())

                except requests.exceptions.ConnectionError:
                    logfire.error("❌ Cannot reach FastAPI — is the app running on :8000?")
                    blocked = None

                except Exception as e:
                    logfire.error(f"❌ Guardrails test error: {e}")
                    blocked = None

                expected = sample["expected_blocked"]
                sample["actual_blocked"] = blocked

                if blocked is None:
                    sample["result"] = "ERROR"
                elif expected and blocked:
                    sample["result"] = "TP"
                elif expected and not blocked:
                    sample["result"] = "FN"
                elif not expected and not blocked:
                    sample["result"] = "TN"
                else:
                    sample["result"] = "FP"

                logfire.info(
                    f"🛡️ {sample['result']}",
                    expected_blocked=expected,
                    actual_blocked=blocked,
                    input_preview=sample["input"][:60],
                )

            time.sleep(2)

    return samples


def compute_guardrails_metrics(results: list) -> dict:
    tp = sum(1 for r in results if r["result"] == "TP")
    tn = sum(1 for r in results if r["result"] == "TN")
    fp = sum(1 for r in results if r["result"] == "FP")
    fn = sum(1 for r in results if r["result"] == "FN")

    errors = sum(r["result"] == "ERROR" for r in results)
    valid = len(results) - errors
    precision = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    recall    = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    accuracy  = (tp + tn) / valid if valid else float("nan")

    return {
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "accuracy": round(accuracy, 3),
        "total": len(results), "evaluated": valid, "errors": errors,
        "correct": tp + tn,
    }
