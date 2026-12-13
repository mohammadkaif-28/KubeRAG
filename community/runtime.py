"""One private Uvicorn worker shared by all Streamlit sessions."""
import atexit
import os
import secrets
import socket
import threading
import time

import uvicorn


def start(app, timeout=120):
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    url = f"http://127.0.0.1:{sock.getsockname()[1]}"
    server = uvicorn.Server(uvicorn.Config(
        app, loop="asyncio", proxy_headers=False, access_log=False, log_config=None,
    ))
    def run():
        with sock:
            server.run(sockets=[sock])
    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    deadline = time.monotonic() + timeout
    while not server.started:
        if not worker.is_alive() or time.monotonic() >= deadline:
            server.should_exit = True
            raise RuntimeError("Local API did not start")
        worker.join(0.1)
    atexit.register(setattr, server, "should_exit", True)
    return url, server, worker


_key = secrets.token_urlsafe(32)


def boot():
    key = _key
    os.environ.update(KUBERAG_ENV="production", KUBERAG_API_KEY=key,
                      LOGFIRE_SEND_TO_LOGFIRE="false", LANGSMITH_TRACING="false",
                      LITELLM_LOCAL_MODEL_COST_MAP="True", TOKENIZERS_PARALLELISM="false")
    url, server, worker = start("app.main:app")
    return url, key, worker
