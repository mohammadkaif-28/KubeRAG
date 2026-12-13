# Single-worker demo setup

Keep requirements.txt for development. The two smaller manifests pin direct
dependencies from the Python 3.11 development environment. Test clean Linux
installs before publishing. Keep ingestion, evaluation and judge keys separate.

## API

- Install with `python -m pip install -r requirements-backend.txt`.
- Set `KUBERAG_ENV=production` and generate a private server secret with
  `python -c "import secrets; print(secrets.token_urlsafe(32))"`. Store it as
  `KUBERAG_API_KEY` on both servers. Never commit it.
- Configure GEMINI_API_KEY, QDRANT_CLUSTER_ENDPOINT and QDRANT_API_KEY.
  Prefer read-only collection access. Set LANGSMITH_TRACING=false and
  LOGFIRE_SEND_TO_LOGFIRE=false unless intentionally enabling telemetry.
- Run `python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1`
  behind HTTPS with a body size limit. Adjust the port for your host.
  Never expose local mode via a proxy.
- GET /health checks liveness only. POST /query and GET /graph require a
  Bearer token in production. The graph renderer may contact an external service.

## Streamlit

Install requirements-ui.txt separately. Set BACKEND_URL to the HTTPS API origin
and use the same KUBERAG_API_KEY in server secrets. Run
`python -m streamlit run ui/st_cloud_ui.py`. Local development can use loopback
without a key. Evaluations against a protected API share its quota.

## Limits

The shared key authenticates the server. Add per-visitor throttling at the edge
before public access. Use unique random thread IDs. Omitting an ID creates an
isolated interaction. Questions accept 1 to 2,000 characters.
Two queries may run concurrently, one per thread. When a key is configured,
the whole instance allows 10 requests per rolling minute and 100 per rolling
day, including guardrail refusals and failed attempts. Local rate limits return
HTTP 429 with Retry-After.

Memory and limits reset on restart. Keep a single worker. The server tracks up
to 32 threads, removing old checkpoints on later traffic after 30 minutes idle
or on the next request after 12 turns. UI history can outlast server memory.
One query can invoke multiple models. Set provider quotas independently.

## Memory sizing before deployment

FlashRank uses the same TinyBERT model and full window batch, with serialized
inference, four intra-op CPU threads and ONNX memory patterns and CPU arena
disabled. If session tuning fails, check logs for fallback to the default session.
LangSmith tracing is opt-in. LiteLLM uses its bundled model cost map by default.
Set LITELLM_LOCAL_MODEL_COST_MAP=False to allow remote updates.

Windows Python 3.11 offline replay of 15 development questions with five saved
passages each preserved all ordered passage IDs. Baseline process working set
after replay was 588 MiB. Optimized runs ended at 435-457 MiB, with peaks of
522-543 MiB. Warm median reranking rose from 92 ms to 118-147 ms in these runs.
A synthetic test pooling three five-passage sets per request reached 790 MiB
peak. These are process measurements without live provider calls. They do not
establish a container limit. Test actual 15-candidate retrieval, long inputs,
concurrency and cold startup under Linux before choosing the hosting tier.

## Local Docker demo

Use Docker Desktop with Linux containers. Create a local .env with GEMINI_API_KEY,
QDRANT_CLUSTER_ENDPOINT and QDRANT_API_KEY. The PowerShell launcher creates a
temporary shared key for this run unless the shell already has one. The shell
value overrides any key from .env for Compose. No key is written to disk by the
launcher. Keep Docker access private since users with engine access can inspect
container environments.

Run `powershell -NoProfile -File .\scripts\start-demo.ps1` from the repo root.
The launcher builds both targets, starts them, checks health, verifies HTTP 401
and 422 with blank queries, and reports startup time and idle memory. This does
not check Qdrant or model responses. The first build downloads FlashRank weights.
Open http://localhost:18501 for chat or http://localhost:18000/health for the API.
These loopback ports can coexist with the original local servers.

For manual Compose use, set KUBERAG_API_KEY in your shell or .env first. To stop
a launcher-created stack without a persistent key, run the following in PowerShell
from the project directory. The temporary value is only for config interpolation.

```powershell
& { $old = $env:KUBERAG_API_KEY
    try {
        $env:KUBERAG_API_KEY = "unused-for-down"
        docker compose down
    } finally { $env:KUBERAG_API_KEY = $old }
}
```

Use `docker build --target backend -t kuberag-api .` or
`docker build --target frontend -t kuberag-ui .` for standalone images.
The backend defaults to port 8000 and the frontend to 8501.

## Streamlit Community Cloud demo

The UI and a loopback-only FastAPI worker share one host. Docker Compose
remains the local two-service setup. No external backend URL or GCP account
is needed. Use only documents that can be shown publicly.

1. Run KubeRAG CI manually on main in GitHub Actions. After unit tests and
   Docker smoke checks pass, the workflow publishes demo-release. To publish
   future successful pushes automatically, set repository variable
   KUBERAG_COMMUNITY_AUTO_DEPLOY to true. No provider keys go into Actions.
2. On share.streamlit.io choose the GitHub repository, branch demo-release,
   entrypoint community/demo.py and Python 3.11. The adjacent requirements
   file installs the UI and backend without evaluation dependencies.
3. In Advanced settings put these top-level values in Secrets only:

       GEMINI_API_KEY = "replace"
       QDRANT_CLUSTER_ENDPOINT = "https://your-cluster.cloud.qdrant.io:443"
       QDRANT_API_KEY = "replace-with-read-only-key"

4. Deploy and check a joke is refused, then ask how to monitor Jobs and
   inspect retrieved passages. Reboot after changing secrets. Check logs
   for memory limits, package failures and model downloads. If a previous
   release worked, revert the problematic change on main and rerun CI.

Use free-tier credentials and check provider quotas separately. Sleeping or
restarting the app clears in-memory history and rate counters. The shared
host may run out of memory during model loading. Keep the demo private
during testing. Never paste billing data, API keys or private documents in chat.
