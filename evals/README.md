# Evaluating retrieval and answers

[Project overview](../README.md) · [Per-question scores](../benchmarks/scores.csv) · [Questions and references](golden_dataset.json)

## Reading the benchmark

The December 2026 snapshot uses 15 single-turn questions across five groups of three. Twelve questions cover Kubernetes and three cover Databricks. The dataset also includes six guardrail cases, scored separately. All 15 responses had five retrieved passages. The evaluation used one fresh thread per question.

| Metric | Mean | Scored | What to inspect |
| --- | ---: | ---: | --- |
| Faithfulness | 1.000 | 15/15 | Does the retrieved evidence support the claims in the answer? |
| Answer relevancy | 0.876 | 15/15 | How closely do questions generated from the answer match the user's question? |
| Context precision | 0.903 | 15/15 | How early do useful passages appear in the ranking? |
| Context recall | 0.978 | 15/15 | How much of the reference answer can the retrieved passages support? |
| Answer correctness | 0.716 | 15/15 | How well does the answer match the reference in factual content and meaning? |
| Tool correctness | 1.000 | 15/15 | How much do the expected and observed tool sets overlap? |

**Scoring protocol.** Capture `d69c356e0ac54fde8d62650695e38788`, format v2. RAGAS 0.4.2 used the Standard prompts, `openai/gpt-oss-120b` on Groq with strict JSON schemas and temperature 0, and `sentence-transformers/all-MiniLM-L6-v2` where embeddings are required. Tool correctness is computed locally as intersection size divided by union size. Two empty sets score 1. Pipeline failures are marked missing.

**Interpretation.** The table reports arithmetic means of the exported three-decimal scores. Heatmap cells display two decimals. The chart colors are visual bands, not acceptance thresholds. The 90 entries represent six measurements of each of the same 15 answers. The set is small, all questions expect `retrieve_documents`, and the scores do not measure conversation quality, general tool selection, HR compliance or production reliability.

The capture predates the latest manifest ranking changes. It is a baseline for comparing a fresh run. Replaying it evaluates the original answers and passages. The earlier partial export was excluded because it truncated evidence and had incomplete judge coverage. Pilot scores with a different judge or fewer prompt examples are also excluded.

### Inspect the snapshot without an API key

From the repository root, run `python benchmarks/report.py`. The only inputs are versioned files. To regenerate the chart from a reviewed score export, run `python benchmarks/report.py --render`.

The public CSV contains the question IDs, questions and six scores. Private source documents, model responses, cached generations and the local budget ledger are excluded. Reproducing the live results requires the matching indexed corpus, configuration and model access. The reference passages in the dataset are never used as substitutes for missing retrieval results.

## Collect a new run

Start the [FastAPI server](../README.md#start-the-api-and-chat) after indexing the documents. Use only documents that you are permitted to send to the configured model providers. Live generation and grading can incur charges.

1. Run `python -m streamlit run evals/app.py --server.port 8502` and open [the dashboard](http://localhost:8502).
2. Review the questions, expected tools and guardrail cases in **Step 1**. Replace the dataset with your own references if you indexed a different corpus.
3. Select **Run Live Pipeline** in **Step 2**. Inspect the actual responses, retrieved passages and routes. The dashboard runs the guardrail cases separately.
4. Set `JUDGE_GROQ` in `.env` for live grading. In **Step 3**, try the first question before running the full set. The sidebar can load saved captures after a restart.

The [capture code](pipeline.py) saves the complete response and retrieved passages after each request. The [runner](run_full.py) retries missing responses through the backend. A complete capture can be graded without running the backend.

## Resume from PowerShell

Set `$capture` to the path printed for your run. The progress command reads local checkpoints and calculates tool scores. It makes no model calls.

```powershell
$capture = 'evals/results/capture-<run-id>.json'
python -m evals.run_full --capture $capture --progress
```

For a full Standard run, the CLI pins GPT-OSS 120B. A new run without `--capture` calls the backend for the full question set. To resume a previous run and wait when the provider supplies a retry time, use the command below.

```powershell
python -m evals.run_full --capture $capture --wait-for-quota
```

- [Checkpoints](scoring.py) match the metric, input, judge settings and scoring protocol. The [judge](judge.py) reuses validated intermediate results and keeps the three answer-relevancy draws separate.
- Each completed metric writes a CSV to `evals/results/<run-id>/`. Inspect `summary.json` for coverage and `evals/results/full-run-status.json` for the last run phase and session usage.
- A missing score stays missing. Review the error before retrying. A partial average may exclude the hardest samples.
- Select **Load saved capture** and open **Step 3** for a local review. The [reader](saved_results.py) checks run identity, row order, questions and valid score ranges. It skips mismatched files.

### Diagnostics

`python -m evals.check_judge` makes live requests with synthetic inputs. It checks integration health only. The following command estimates Context Precision user-prompt tokens. The tokenizer vocabulary may need a first download.

```powershell
python -m evals.precision_check --capture $capture
```

Add `--ids 2 --score standard` for a live check of one question. Compact mode removes demonstration examples and writes separate checkpoints. Keep prompts and judge settings consistent when comparing experiments.

### Optional paid scoring

Only one scorer should use a given run at a time. For a complete saved capture on a Developer account, check current pricing and stop any previous scorer before starting fast mode.

```powershell
python -m evals.run_full --capture $capture --fast-budget
```

Fast mode spaces calls by one second and skips the fixed sample and metric delays. For a recurring precision failure, append `--defer-precision-id 14` with the affected ID. Other metrics and rows run first. Output stays in capture order. Recognized HTTP 400 output parsing failures leave the affected sample unscored. Other provider errors pause the run.

The [local budget estimate](budget.py) uses configured rates of $0.33 and $0.71 per million input and output tokens respectively. Verify those constants before use. It reserves the full context and maximum output before dispatch, then reconciles against returned token usage. Failed requests without confirmed usage keep their reservation. The scorer pauses before a reservation would exceed $0.20. Keep `evals/results/fast-budget.sqlite3` across restarts.

This limit covers only the local fast scorer. It does not control provider billing, other API consumers, taxes, currency conversion or pricing changes.
