"""Gemini Embedding 2 REST calls with one vector per indexed text."""
import time

import requests

from app.config import settings

BATCH_SIZE = 50
_GEMINI_DIM = 3072
_MODEL = "models/gemini-embedding-2"
_URL = "https://generativelanguage.googleapis.com/v1beta/" + _MODEL


def _request(texts: list[str], *, batch: bool) -> list[list[float]]:
    if not settings.GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is required for embeddings")
    # Embedding 2 takes raw content without the legacy taskType field.
    items = [{"model": _MODEL, "content": {"parts": [{"text": text}]},
              "outputDimensionality": _GEMINI_DIM} for text in texts]
    method = "batchEmbedContents" if batch else "embedContent"
    payload = {"requests": items} if batch else items[0]
    for attempt in range(4):
        response = requests.post(
            f"{_URL}:{method}", headers={"x-goog-api-key": settings.GEMINI_API_KEY},
            json=payload, timeout=(5, 30), allow_redirects=False,
        )
        if response.status_code != 429 or attempt == 3:
            break
        time.sleep(2 ** attempt)
    response.raise_for_status()
    data = response.json()
    embeddings = data["embeddings"] if batch else [data["embedding"]]
    vectors = [item["values"] for item in embeddings]
    if len(vectors) != len(texts) or any(len(v) != _GEMINI_DIM for v in vectors):
        raise ValueError("Unexpected Gemini embedding count or dimension")
    return vectors


def get_embedding_dim() -> int:
    return len(embed_query("probe"))


def embed_query(query: str) -> list[float]:
    return _request([query], batch=False)[0]


def embed_texts(texts: list[str]) -> list[list[float]]:
    vectors = []
    for i in range(0, len(texts), BATCH_SIZE):
        vectors.extend(_request(texts[i:i + BATCH_SIZE], batch=True))
    return vectors
