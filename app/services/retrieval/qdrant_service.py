import logfire
from app.config import settings
from app.services.retrieval.embedding import embed_query
from app.services.retrieval.errors import RetrievalUnavailableError
from app.services.retrieval.qdrant_connection import get_qdrant_client


def search_enterprise_knowledge(query: str, limit: int = 8):
    """
    Performs a high-precision search in the enterprise knowledge base.
    Uses the modern query_points interface.
    """
    try:
        with logfire.span("Query embedding"):
            query_vector = embed_query(query)
        if len(query_vector) != 3072:
            raise ValueError("Query embedding must match the indexed 3072-dimensional Gemini vectors.")

        # Using query_points - the modern standard for Qdrant
        client = get_qdrant_client()
        with logfire.span("Qdrant vector search"):
            response = client.query_points(
                collection_name=settings.QDRANT_COLLECTION,
                query=query_vector,
                limit=min(limit * 3, 100),
                with_payload=True,
            )

        results = []
        seen = set()
        for res in response.points:
            payload = res.payload or {}
            content = payload.get("text", "")
            if not isinstance(content, str) or not content.strip():
                continue
            if content in seen:
                continue
            seen.add(content)
            results.append({
                "content": content,
                "source": payload.get("source", "Unknown"),
                "score": res.score
            })
        
        return results[:limit]
    except Exception as e:
        logfire.exception("Document retrieval failed")
        raise RetrievalUnavailableError("Document retrieval is temporarily unavailable.") from e


def search_identifier_chunks(query: str, limit: int = 10):
    """Supplement dense candidates using exact technical identifiers from the query."""
    import re
    from qdrant_client import models
    identifiers = list(dict.fromkeys(re.findall(r"\b[a-zA-Z][\w]*(?:[-.][\w]+)+\b", query)))[:3]
    if not identifiers:
        return []
    client = get_qdrant_client()
    found = []
    for identifier in identifiers:
        points, _ = client.scroll(
            collection_name=settings.QDRANT_COLLECTION,
            scroll_filter=models.Filter(must=[models.FieldCondition(
                key="text", match=models.MatchText(text=identifier))]),
            limit=limit, with_payload=True, with_vectors=False,
        )
        for point in points:
            text = (point.payload or {}).get("text", "")
            if isinstance(text, str) and text.strip():
                found.append({"content": text, "source": (point.payload or {}).get("source", "Unknown")})
    return found
