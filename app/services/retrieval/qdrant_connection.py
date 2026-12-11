"""Shared connection settings for ingestion and retrieval."""
from functools import lru_cache
from urllib.parse import urlsplit

from qdrant_client import QdrantClient
from app.config import settings


def connection_options() -> dict:
    if not settings.QDRANT_URL:
        raise ValueError("QDRANT_CLUSTER_ENDPOINT is required.")
    endpoint = urlsplit(settings.QDRANT_URL)
    cloud = bool(endpoint.hostname and endpoint.hostname.endswith(".qdrant.io"))
    # Respect an explicit URL port. Cloud REST traffic otherwise uses HTTPS 443.
    port = endpoint.port or (443 if cloud and endpoint.scheme == "https" else 6333)
    return {
        "url": settings.QDRANT_URL,
        "api_key": settings.QDRANT_API_KEY,
        "port": port,
        "prefer_grpc": False,
        "timeout": settings.QDRANT_TIMEOUT_SECONDS,
    }


@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    return QdrantClient(**connection_options())
