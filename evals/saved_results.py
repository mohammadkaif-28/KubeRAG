"""Load only the CSVs that belong to a selected evaluation capture."""
import json
import re
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).parent / "results"
METRICS = {
    "faithfulness": "Faithfulness",
    "answer_relevancy": "Answer Relevancy",
    "context_precision": "Context Precision",
    "context_recall": "Context Recall",
    "answer_correctness": "Answer Correctness",
    "tool_correctness": "Tool Correctness",
}


def list_captures(folder=RESULTS):
    # Exclude derived precision reports and other non-capture JSON files.
    files = [p for p in folder.glob("capture-*.json")
             if re.fullmatch(r"capture-[a-zA-Z0-9]+\.json", p.name)]
    return sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)


def load_capture(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or data.get("capture_version") != 2:
        raise ValueError("Select a version 2 live capture.")
    run_id = data.get("run_id")
    if not isinstance(run_id, str) or not run_id.isalnum() or path.stem != f"capture-{run_id}":
        raise ValueError("The saved run ID does not match the capture filename.")
    samples = data.get("rag_samples")
    if not isinstance(samples, list) or not samples or not all(
        isinstance(row, dict) and isinstance(row.get("question"), str)
        and isinstance(row.get("domain"), str) and "id" in row for row in samples
    ):
        raise ValueError("This capture has no usable samples.")
    return data


def load_tables(folder, samples):
    questions = [s["question"] for s in samples]
    frames, invalid = {}, []
    for key, name in METRICS.items():
        path = folder / f"{key}.csv"
        if not path.exists():
            continue
        try:
            df = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False, dtype=str)
            if df["question"].tolist() != questions or not df["status"].isin(["ok", "error"]).all():
                raise ValueError("Unmatched questions or status")
            valid = df["status"].eq("ok")
            values = pd.to_numeric(df[key].where(valid), errors="coerce").astype(float)
            if not values[valid].between(-1 if key == "answer_relevancy" else 0, 1).all():
                raise ValueError("Invalid score")
            df[key] = values
            frames[key] = df[["question", key, "status", "error"]]
        except (OSError, KeyError, ValueError):
            invalid.append(name)
    return frames, invalid
