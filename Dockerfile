FROM python:3.11-slim-bookworm AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    LOGFIRE_SEND_TO_LOGFIRE=false LANGSMITH_TRACING=false
RUN useradd --create-home --uid 10001 kube
WORKDIR /srv/kuberag

FROM base AS frontend
COPY requirements-ui.txt .
RUN python -m pip install --no-cache-dir -r requirements-ui.txt && python -m pip check
COPY ui/ ui/
COPY scripts/container_smoke.py ./
USER kube
EXPOSE 8501
HEALTHCHECK --interval=10s --timeout=5s --start-period=30s --retries=5 \
  CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8501/_stcore/health',timeout=3).close()"
CMD ["python","-m","streamlit","run","ui/app.py","--server.address=0.0.0.0","--server.port=8501","--server.headless=true","--server.fileWatcherType=none","--browser.gatherUsageStats=false"]

FROM base AS backend
ENV KUBERAG_ENV=production LITELLM_LOCAL_MODEL_COST_MAP=True TOKENIZERS_PARALLELISM=false
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY requirements-backend.txt .
RUN python -m pip install --no-cache-dir -r requirements-backend.txt && python -m pip check
USER kube
RUN python -c "from flashrank import Ranker; Ranker(cache_dir='/tmp/flashrank')"
COPY app/ app/
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=120s --retries=5 \
  CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health',timeout=3).close()"
CMD ["python","-m","uvicorn","app.main:app","--host","0.0.0.0","--port","8000","--workers","1","--no-proxy-headers"]
