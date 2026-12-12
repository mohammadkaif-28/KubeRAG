# KubeRAG — Agentic Kubernetes Assistant

Ask about Kubernetes Jobs, autoscaling or `kubectl`, then inspect the passages behind the answer. KubeRAG uses LangGraph to plan follow-ups, Qdrant and FlashRank to find relevant documentation, and Gemini through LiteLLM to generate answers.

> **Try a conversation**
>
> What does `parallelism` control in the `job-wq-2` manifest?
>
> How many Pods can run at once in that example?

[Architecture](#architecture) · [Run locally](#run-locally) · [Per-question scores](benchmarks/scores.csv) · [Evaluation guide](evals/README.md)

## V3 evaluation

**Answer correctness improved from 0.716 to 0.794 on the same 15 development questions.** Ten scores increased and five decreased. The 0.850 goal remains open. These are fresh pipeline responses from commit `0248cd2`, scored with the original GPT-OSS 120B judge configuration. Earlier prompt experiments are excluded.

| Measure | Baseline | V3 | Paired questions |
| --- | ---: | ---: | ---: |
| Answer correctness, all domains | 0.716 | 0.794 | 15/15 |
| Answer correctness, Kubernetes | 0.720 | 0.842 | 12/12 |
| Answer correctness, Databricks | 0.699 | 0.605 | 3/3 |
| Faithfulness | 1.000 | 1.000 | 15/15 |
| Context recall | 0.978 | 1.000 | 15/15 |
| Context precision, matched subset | 0.896 | 0.979 | 14/15 |
| Answer relevancy, matched subset | 0.835 | 0.782 | 7/15 |
| Tool correctness | 1.000 | 1.000 | 15/15 |

The largest gains were on Job API details (Q12) and Minikube startup (Q13). All three Databricks scores fell. For example, Q7 returned the CLI command but omitted the example and output details in the reference.

**Scoring coverage.** The [V3 scorecard](benchmarks/v3-development.csv) has 81 of 90 scores. Both columns use the same question IDs for each metric. Q5 is missing from context precision after a judge JSON validation error. The budget stopped answer relevancy after Q7. Blanks are excluded from the means. The partial relevancy decline warrants review, and neither partial metric represents the full dataset.

**Context precision sensitivity.** The first four cached relevance verdicts for Q5 were `[1, 0, 0, 0]`. With those fixed, a fifth verdict of 0 gives Q5 an average precision of 1.000. A fifth verdict of 1 gives (1 + 2/5) / 2 = 0.700. Adding either result to the 14 scored cases puts the 15-question mean between **0.960 and 0.980**. This range is conditional. The scorecard leaves Q5 blank.

### Independent Kubernetes retrieval check

The frozen set contains 27 standalone cases, five follow-ups with a preceding turn in the same thread, and three questions requiring live cluster data. The questions were held out during tuning and use the same document collection. All 35 final responses were captured.

| Answerable cases | Any expected passage at rank 1 | Any in top 5 | All in top 5 |
| --- | ---: | ---: | ---: |
| Standalone | 22/27 | 25/27 | 24/27 |
| Follow-ups | 5/5 | 5/5 | 5/5 |
| Combined | 27/32 | 30/32 | 29/32 |

The [retrieval audit](benchmarks/v3-heldout.csv) checks whether a complete reference excerpt occurs in a returned passage after whitespace normalization. It found 46 of 50 excerpts. A paraphrase can miss this check. These counts measure evidence retrieval only. Held-out RAGAS scores are pending.

**Abstention needs work.** In a manual review, one of three responses explicitly explained that live data was unavailable. Another request was blocked as off-topic and the third received a monitoring command without a clear limitation. None invented the requested live value.

## Original baseline

The baseline covers 12 Kubernetes questions and three Databricks questions.

**All 90 scores are present.** The judge found every answer grounded in the retrieved text, yet answer correctness averaged **0.716**. Two questions explain why these metrics need to be read together.

![15 questions scored on six metrics. Mean faithfulness 1.000, answer relevancy 0.876, context precision 0.903, context recall 0.978, answer correctness 0.716 and tool correctness 1.000.](benchmarks/scores.svg)

- **Q2 · The right passage came late.** Asked about `parallelism` in `job-wq-2`, the assistant explained the concurrency limit and returned the value `2`. Context recall was **1.000**, but precision was **0.250**. The key passage appeared fourth. The [ranking code](app/services/retrieval/ranking_service.py) now prioritizes matching manifest names and fields. The same passage ranked first in the V3 capture and Q2 context precision rose to **1.000**.
- **Q7 · A short answer met a longer reference.** Asked for a Databricks CLI command, the assistant returned `databricks jobs get <job-id>`. The reference also gave an example and described several output fields. Faithfulness was **1.000** and correctness was **0.406**. This is a reason to review what the question requires before making every answer longer.

**Method.** Each question started a separate conversation. RAGAS 0.4.2 used GPT-OSS 120B on Groq as judge, with local MiniLM embeddings for the metrics that need them. Tool correctness compares the expected and observed sets of tools. All 15 questions expected retrieval, so the perfect tool score only covers that route. A separate [guardrail smoke test](evals/golden_dataset.json) passed six cases, three expected blocks and three expected passes.

### Verify the baseline in seconds

With Python 3.11, run this from the repository root. No packages, keys or server required.

```shell
python benchmarks/report.py
```

The script matches question IDs and text against the [reference dataset](evals/golden_dataset.json), recalculates the six means from the exported CSV and checks the chart. [Benchmark notes](evals/README.md#reading-the-benchmark) explain the sample, rounding and limitations. The raw captures and source documents stay local.

## Architecture

The [indexer](app/ingestion/processor.py) parses documents and stores text with Gemini embeddings in Qdrant. A separate text index helps match literal names such as `job-wq-2`. Both searches read from the same collection.

For each chat turn, [FastAPI](app/main.py) checks the input before invoking [LangGraph](app/agents/graph.py). The planner can use the previous turn to resolve phrases such as "that example" into a standalone search query.

```mermaid
flowchart TD
    UI["KubeRAG chat"] --> API["FastAPI /query"]
    API --> Gate{"Input checks and NeMo"}
    Gate -->|Block or handle dialog| Direct["Direct response"]
    Gate -->|Pass| Plan{"LangGraph planner"}
    Plan -->|Conversation| Chat["Gemini via LiteLLM"]
    Chat --> ChatResult["Conversational reply"]
    Plan -->|Technical query| Search["Qdrant vector and identifier search"]
    Search --> Rank["FlashRank and lexical ranking"]
    Rank -->|Up to five passages| Answer["Gemini via LiteLLM"]
    Rank -->|No usable text| Empty["Explain missing evidence"]
    Answer --> Result["Answer and retrieved passages"]
    Result -.->|Evaluation runs only| Capture["Saved responses"]
    Capture --> Eval["RAGAS and tool checks"]
```

The [evaluation pipeline](evals/pipeline.py) starts a fresh thread for each reference question. It records the answer, passages and tool calls so that [scoring](evals/scoring.py) can resume without repeating retrieval or generating new answers. Normal chat requests do not call the Groq judge.

| Engineering decision | How it works |
| --- | --- |
| [Preserve context across turns](app/agents/nodes/planner.py) | The planner uses recent messages to resolve follow-ups. A technical question still triggers retrieval when it repeats an earlier question. |
| [Keep exact identifiers](app/services/retrieval/qdrant_service.py) | Qdrant returns up to 15 distinct vector candidates. A text index adds candidates for identifiers such as `job-wq-2`. |
| [Rank long passages](app/services/retrieval/ranking_service.py) | FlashRank scores overlapping windows. Reciprocal rank fusion combines semantic, lexical and original candidate ranks. The responder receives the original passages. |
| [Handle missing evidence](app/agents/nodes/responder.py) | Empty retrieval skips generation. A retrieval outage returns HTTP 503. Rate limits and model timeouts have separate error responses. |
| [Resume interrupted evaluations](evals/scoring.py) | Scores are keyed by metric, configuration and inputs. A restart reuses completed work. Failed samples stay visible as missing values. |

## Run locally

Use Python 3.11 and PowerShell. The offline report above works independently of these setup steps.

```powershell
git clone https://github.com/mohammadkaif-28/KubeRAG.git
cd KubeRAG
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Set `GEMINI_API_KEY`, `QDRANT_CLUSTER_ENDPOINT` and `QDRANT_API_KEY` in `.env`. The chat uses [Gemini through the LiteLLM SDK](app/gateway/client.py). `JUDGE_GROQ` is only needed for live scoring. Keep tracing off when working with sensitive data.

### Index a document

Place a PDF, DOCX, PPTX, HTML or TXT file in `DATA/true_data/`. Use a collection you control. If it already contains the same documents, skip ingestion to avoid duplicate points.

```powershell
python -m app.ingestion.processor DATA/true_data true
python -m app.services.retrieval.setup_search_index
python -m app.services.retrieval.check_connection
```

The [ingestion pipeline](app/ingestion/processor.py) groups paragraphs with a 1,500-character target and zero overlap. Long paragraphs can exceed the target. It writes JSON locally, then indexes 3,072-dimensional Gemini embeddings in the `enterprise_rag` cosine collection. Ingestion and search must use the same [embedding model](app/services/retrieval/embedding.py).

### Start the API and chat

Use separate terminals with the virtual environment activated.

```powershell
python -m uvicorn app.main:app --port 8000
```

```powershell
python -m streamlit run ui/app.py --server.port 8501
```

Open [chat](http://localhost:8501) or [FastAPI docs](http://localhost:8000/docs). For a Kubernetes corpus, try a question followed by a short follow-up using the same thread.

```powershell
foreach ($q in @('What is Horizontal Pod Autoscaling?', 'Which metrics does it use?')) {
    $body = @{ q = $q; thread_id = 'demo-hpa' } | ConvertTo-Json
    Invoke-RestMethod -Method Post -Uri http://localhost:8000/query -ContentType application/json -Body $body |
        Select-Object answer, tools_called, guardrail_action, sources
}
```

### Test and evaluate

```powershell
python -m pytest tests -q
python -m streamlit run evals/app.py --server.port 8502
```

The [evaluation dashboard](http://localhost:8502) compares captured answers, references and ranked passages. Load a saved run to inspect its scores without contacting a judge. A fresh checkout includes the public scorecard. To collect your own responses and score them, follow the [evaluation guide](evals/README.md).

## Limits and next steps

- Test multi-turn Kubernetes troubleshooting, ambiguous resource names and questions the indexed documents cannot answer.
- Preserve file names and page references through reranking. The chat currently exposes retrieved text.
- Replace in-process conversation memory and cache with durable, user-isolated storage before deployment. A `thread_id` identifies a conversation and provides no authentication.

## Project origin

Adapted from [d-hackmt/8hr-MARATHON](https://github.com/d-hackmt/8hr-MARATHON). This implementation replaces Portkey with LiteLLM, adds identifier-aware ranking and explicit route reporting, and separates response capture from resumable scoring and offline review.
