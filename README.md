# HR Policy Assistant

A document question-answering application with an ingestion pipeline and a conversational retrieval pipeline built using FastAPI, LangGraph, Qdrant, Gemini, LiteLLM, and Streamlit.

**Current milestone: ingestion and retrieval implemented; formal RAG evaluation pending.** Local manual testing has produced answers to Kubernetes and scaling questions. This confirms basic interaction, not measured accuracy or grounding.

The project is intended for HR policy assistance. The current planner and guardrail prompts target enterprise IT topics such as Kubernetes, Intel hardware, and networking. HR-specific configuration and validation remain future work.

## Project progress

| Component | Current status |
| --- | --- |
| Document parsing and chunking | Implemented |
| Gemini embeddings and Qdrant indexing | Implemented |
| Conversation-aware query planning | Implemented; follow-up quality needs evaluation |
| Vector retrieval and FlashRank reranking | Implemented |
| Context-based answer generation | Implemented; grounding needs evaluation |
| FastAPI API and Streamlit chat UI | Implemented and manually exercised locally |
| NeMo Guardrails | Integrated; effectiveness not benchmarked |
| Offline regression tests | Included; separate from answer-quality evaluation |
| Formal RAG evaluation | Pending; no quality scores reported |
| Production deployment | Pending |

## How it works

### Ingestion

1. Load PDF, DOCX, PPTX, HTML, or TXT documents from a directory.
2. Group paragraphs into chunks with a target of 1,500 characters and zero overlap. This is paragraph-based chunking, not embedding-based semantic segmentation; individual long paragraphs can exceed the target.
3. Save extracted chunks locally as JSON.
4. Generate vectors with `gemini-embedding-2-preview` (3,072 dimensions).
5. Index vectors and text payloads in the Qdrant `enterprise_rag` collection using cosine distance.

### Retrieval and answering

1. The Streamlit interface sends a question and session-specific `thread_id` to FastAPI.
2. NeMo Guardrails processes the input before the graph runs.
3. The LangGraph planner uses recent conversation history to produce a standalone search query or route a conversational request directly to the responder.
4. Technical questions use Gemini query embeddings to retrieve up to 15 candidates from Qdrant.
5. FlashRank reranks candidates and keeps up to 5 chunks. If reranking fails, the original retrieval order is used.
6. The responder sends the context and conversation history through the LiteLLM Python SDK to Gemini. Its prompt instructs it to answer from the supplied context and acknowledge insufficient evidence.
7. The UI displays the answer, workflow status, and expandable retrieved context.

LangGraph memory and LiteLLM response caching are in-process. They are not durable across backend restarts. The current gateway configures one model, `gemini/gemini-3.5-flash-lite`; it does not configure a secondary model fallback or require a separate LiteLLM proxy server.

## Technology stack

| Purpose | Implementation |
| --- | --- |
| Backend | FastAPI, Uvicorn |
| Chat interface | Streamlit |
| Workflow and memory | LangGraph, MemorySaver |
| LLM access | LiteLLM SDK and LangChain LiteLLM integration |
| Generation | Gemini, configured in `app/gateway/client.py` |
| Embeddings | Gemini embedding-2-preview, 3,072 dimensions |
| Vector database | Qdrant |
| Reranking | FlashRank |
| Guardrails | NVIDIA NeMo Guardrails |
| Parsing | Unstructured, pypdf, pdfplumber, BeautifulSoup and Office parsers |
| Observability | Logfire instrumentation; optional LangSmith tracing |

## Local setup

Use Python 3.11. Run the following from the repository root in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Configure `.env`:

| Variable | Purpose |
| --- | --- |
| `GEMINI_API_KEY` | Access to the configured generation and embedding models |
| `QDRANT_CLUSTER_ENDPOINT` | Qdrant cluster URL |
| `QDRANT_API_KEY` | Qdrant cluster credentials |
| `QDRANT_TIMEOUT_SECONDS` | Qdrant timeout; defaults to 15 seconds |
| `LOGFIRE_SEND_TO_LOGFIRE` | Set to `false` for local logging without remote export |
| `LANGSMITH_TRACING` | Set to `false` to disable optional LangSmith tracing |
| `BACKEND_URL` | Optional UI backend URL; defaults to `http://localhost:8000` |

For remote tracing, configure the corresponding provider credentials (`LOGFIRE_TOKEN` or `LANGSMITH_API_KEY`). Model access and quotas depend on your provider account. The model identifiers above describe this repository's configuration.

### Ingest documents

Place documents in `DATA/true_data/`, then run:

```powershell
.\.venv\Scripts\python.exe -m app.ingestion.processor DATA/true_data true
```

The final argument labels the source type as `true`. Inspect `processed_data/true/` for extracted chunks and the indexing logs or Qdrant collection for successful uploads. JSON is written before embeddings are requested, so a JSON file alone does not confirm indexing.

Use the same embedding model for ingestion and retrieval. Re-running ingestion assigns new point IDs and can create duplicates; skip this step if your documents are already indexed.

### Check Qdrant connectivity

```powershell
.\.venv\Scripts\python.exe -m app.services.retrieval.check_connection
```

This read-only diagnostic checks connectivity, collection dimensions, point count, and sample text payloads. It does not evaluate answer quality or test Gemini. HTTPS cloud URLs without an explicit port use REST port 443; explicit ports are respected.

### Start the application

Backend terminal:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000
```

UI terminal:

```powershell
.\.venv\Scripts\python.exe -m streamlit run ui/app.py
```

Open the chat at [localhost:8501](http://localhost:8501) and API documentation at [localhost:8000/docs](http://localhost:8000/docs).

### API example

```powershell
$body = @{ q = 'What is Kubernetes?'; thread_id = 'local-demo' } | ConvertTo-Json
Invoke-RestMethod -Uri 'http://localhost:8000/query' -Method Post -ContentType 'application/json' -Body $body
```

Reuse the thread ID for follow-up questions. Use distinct IDs for separate conversations. The response contains `question`, `answer`, `status`, `sources`, and a legacy `thought_process` field containing workflow labels such as search terms and chunk counts.

## Failure handling

- Embedding or vector retrieval errors return HTTP 503 and skip answer generation.
- A search with no usable context returns `status: no_context` and skips generation.
- Model timeouts handled by the API return HTTP 504; other unhandled failures return HTTP 500.
- Guardrail-handled responses are identified separately and skip retrieval.
- Embedding failures do not silently switch to a different embedding model.

## Regression checks

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The tests cover planner routing, gateway behavior, error handling, embedding consistency, empty-context handling, and in-memory Qdrant retrieval. These checks do not measure end-to-end answer correctness, retrieval relevance, or guardrail robustness.

## Current limitations and next steps

- Build an evaluation set with questions, reference answers, and supporting passages; measure context precision, context recall, faithfulness, and answer relevancy.
- Validate follow-up questions, unsupported questions, and domain switching.
- Refine answer formatting and explanations; manual testing has shown formatting artifacts and answers that jump from scaling directly to autoscaling.
- Preserve document names and page metadata through reranking for traceable citations. The current UI shows retrieved text chunks, not verified page-level citations.
- Adapt prompts and guardrails to HR policies and validate against HR documents.
- Add ingestion deduplication and persistent conversation storage.
- Address deployment requirements including authentication, user isolation, and dependency pinning before production use.

Evaluation-related dependencies in `requirements.txt` do not imply that evaluation has been completed. No benchmark results are claimed at this milestone.

## Repository layout

| Path | Purpose |
| --- | --- |
| `app/ingestion/` | Document loaders, paragraph chunking, indexing |
| `app/services/retrieval/` | Embeddings, Qdrant search, reranking and diagnostics |
| `app/agents/` | LangGraph state, graph, planner, retriever and responder |
| `app/gateway/` | LiteLLM model routing and caching |
| `app/guardrails/` | NeMo configuration and input gate |
| `app/main.py` | FastAPI endpoints |
| `ui/app.py` | Local Streamlit interface |
| `tests/` | Offline regression checks |

Credentials, local environments, raw documents (`DATA/`), and extracted chunks (`processed_data/`) are excluded by `.gitignore`. Keep private source documents and API keys out of commits.
