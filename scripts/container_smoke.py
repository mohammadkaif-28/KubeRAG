"""Run inside the UI container. No external model calls."""
import os
import time

import requests


def check():
    url = os.environ["BACKEND_URL"].rstrip("/")
    key = os.environ["KUBERAG_API_KEY"]
    with requests.Session() as client:
        client.trust_env = False
        start = time.monotonic()
        for endpoint in (url + "/health", "http://127.0.0.1:8501/_stcore/health"):
            response = client.get(endpoint, timeout=5)
            if response.status_code != 200:
                raise RuntimeError("Health probe failed")
        print(f"Two health probes: {(time.monotonic()-start)*1000:.1f} ms")
        # Invalid input ensures no model call even if authentication regresses.
        for headers, expected in [({}, 401), ({"Authorization": "Bearer " + key}, 422)]:
            result = client.post(url + "/query", json={"q": " "}, headers=headers,
                                 timeout=10, allow_redirects=False)
            if result.status_code != expected:
                raise RuntimeError(f"Expected HTTP {expected}, got {result.status_code}")
        print("UI, API, service DNS, authentication and input validation passed.")


if __name__ == "__main__":
    check()
