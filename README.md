# HR Policy Assistant

This project is being built to answer HR policy questions from source documents. The first milestone covers ingestion. It extracts text, splits it into chunks, saves a local JSON copy, and indexes the chunks in Qdrant with their source filename and source type. The end-to-end retrieval and question-answering pipeline is planned for a later milestone.

## Run ingestion

From the project root in PowerShell, create a Python 3.11 environment and install the dependencies.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `QDRANT_CLUSTER_ENDPOINT` and `QDRANT_API_KEY` in `.env` for your Qdrant Cloud cluster. Set `GEMINI_API_KEY` to use Gemini embeddings. If the initial Gemini probe fails, the pipeline attempts to load `all-mpnet-base-v2` locally. The first local run may need to download the model.

Place your PDF, DOCX, PPTX, HTML, or TXT files in `DATA/true_data/`, then run:

```powershell
.\.venv\Scripts\python.exe -m app.ingestion.processor DATA/true_data true
```

The final argument labels the documents with the source type `true`. Look in `processed_data/true/` to inspect the extracted chunks. Check the per-file indexing log or the `enterprise_rag` collection in Qdrant to confirm upload. The processor writes the JSON before requesting embeddings.

## Current behavior

- The splitter groups paragraphs with a target of 1,500 characters and zero overlap. A single long paragraph can exceed the target.
- Each ingestion run assigns new point IDs. Ingesting the same file twice can create duplicates.
- Keep the embedding model consistent across runs against one collection. The Gemini and local paths use different vector dimensions.
