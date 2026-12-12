"""Verify the public benchmark against the question set. Standard library only."""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
METRICS = {
    "faithfulness": "Faithfulness",
    "answer_relevancy": "Answer relevancy",
    "context_precision": "Context precision",
    "context_recall": "Context recall",
    "answer_correctness": "Answer correctness",
    "tool_correctness": "Tool correctness",
}


def read_scores():
    dataset = (HERE.parent / "evals" / "golden_dataset.json").read_text(encoding="utf-8-sig")
    questions = json.loads(dataset)["rag_samples"]
    with (HERE / "scores.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 15 or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Expected 15 unique question IDs.")
    for question, row in zip(questions, rows, strict=True):
        if str(question["id"]) != row["id"] or question["question"] != row["question"]:
            raise ValueError(f"Unexpected question at ID {row['id']}")
        for key in METRICS:
            value = float(row[key])
            minimum = -1 if key == "answer_relevancy" else 0
            if not math.isfinite(value) or not minimum <= value <= 1:
                raise ValueError(f"Invalid {key} at ID {row['id']}")
            row[key] = value
    return rows


def chart(rows):
    """Render an accessible, self-contained SVG using the exported scores."""
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 490" role="img">',
        '<title>KubeRAG evaluation across 15 questions</title>',
        '<desc>Six rows show individual scores and their means. Exact values are in scores.csv.</desc>',
        '<rect width="1160" height="490" rx="20" fill="#101c2e"/>',
        '<g font-family="Segoe UI, Arial, sans-serif" fill="#f1f6fa">',
        '<text x="34" y="51" font-size="28" font-weight="700">KubeRAG · Answer quality and retrieval</text>',
        '<text x="1126" y="50" text-anchor="end" font-size="18" fill="#9ce8db">90 / 90 scored</text>',
        '<path d="M34 78 H1126 M34 425 H1126" stroke="#364456"/>',
        '<text x="34" y="111" font-size="15" fill="#abc0d5">METRIC</text>',
        '<text x="1082" y="111" text-anchor="middle" font-size="15" fill="#abc0d5">MEAN</text>',
    ]
    for i, row in enumerate(rows):
        parts.append(f'<text x="{266+52*i}" y="111" text-anchor="middle" '
                     f'fill="#abc0d5" font-size="15">Q{row["id"]}</text>')
    for index, (key, label) in enumerate(METRICS.items()):
        y = 128 + index * 48
        mean = statistics.mean(row[key] for row in rows)
        parts.append(f'<text x="34" y="{y+25}" font-size="19">{label}</text>')
        for i, row in enumerate(rows):
            x, score = 242 + 52 * i, row[key]
            color = "#80dfc5" if score >= .90 else "#a4ccef" if score >= .75 else "#ffcb8d"
            parts.append(f'<rect x="{x}" y="{y}" width="48" height="39" rx="5" fill="{color}"/>')
            parts.append(f'<text x="{x+24}" y="{y+25}" text-anchor="middle" '
                         f'font-size="16" fill="#0c2131">{score:.2f}</text>')
        parts.append(f'<text x="1082" y="{y+26}" text-anchor="middle" font-size="21" '
                     f'font-weight="700">{mean:.3f}</text>')
    for x, color, label in [(34, "#80dfc5", "0.90 and above"), (214, "#a4ccef", "0.75 to &lt;0.90"),
                            (389, "#ffcb8d", "Below 0.75")]:
        parts.append(f'<rect x="{x}" y="451" width="14" height="14" rx="3" fill="{color}"/>')
        parts.append(f'<text x="{x+23}" y="464" font-size="16">{label}</text>')
    parts.append('<text x="1126" y="464" text-anchor="end" font-size="16" fill="#abc0d5">'
                 'Kubernetes and Databricks  /  15 questions</text>')
    return "\n".join([*parts, "</g>", "</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", action="store_true", help="Regenerate the README chart.")
    args = parser.parse_args()
    scores = read_scores()
    for key, label in METRICS.items():
        lowest = min(scores, key=lambda row: row[key])
        mean = statistics.mean(row[key] for row in scores)
        print(f"{label:<22} {mean:.3f}   {len(scores)}/{len(scores)} scored   min {lowest[key]:.3f}")
    svg = HERE / "scores.svg"
    if args.render:
        svg.write_text(chart(scores), encoding="utf-8", newline="\n")
    elif svg.read_text(encoding="utf-8") != chart(scores):
        raise SystemExit("The chart differs from scores.csv. Check the export before regenerating it.")
