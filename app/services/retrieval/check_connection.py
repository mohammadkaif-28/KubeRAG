"""Read-only check: python -m app.services.retrieval.check_connection"""
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from app.config import settings
from app.services.retrieval.qdrant_connection import connection_options, get_qdrant_client


def main() -> int:
    client = None
    try:
        options = connection_options()
        print(f"REST port: {options['port']}; timeout: {options['timeout']} seconds")
        client = get_qdrant_client()
        info = client.get_collection(settings.QDRANT_COLLECTION)
        vectors = info.config.params.vectors
        size = getattr(vectors, "size", None)
        print(f"Collection: {settings.QDRANT_COLLECTION}; points: {info.points_count}; dimensions: {size}")
        if size != 3072:
            print("FAIL: collection must contain unnamed 3072-dimensional Gemini vectors.")
            return 1
        if not info.points_count:
            print("FAIL: collection is empty. Index documents before querying.")
            return 1
        # Read a few payloads without displaying document contents.
        points, _ = client.scroll(settings.QDRANT_COLLECTION, limit=5, with_payload=True, with_vectors=False)
        usable = sum(isinstance((p.payload or {}).get("text"), str) and
                     bool((p.payload or {})["text"].strip()) for p in points)
        print(f"Sample payloads with usable text: {usable}/{len(points)}")
        if not usable:
            print("FAIL: sampled points have no usable text payloads.")
            return 1
        print("PASS: Qdrant is reachable and the sampled collection data is compatible.")
        return 0
    except UnexpectedResponse as exc:
        print(f"FAIL: Qdrant returned HTTP {exc.status_code}. Check API key permissions and collection name.")
        return 1
    except ResponseHandlingException as exc:
        print(f"FAIL: connection error ({type(exc.source).__name__}). Check network access and cluster availability.")
        return 1
    except Exception as exc:
        print(f"FAIL: {type(exc).__name__}. Check QDRANT_CLUSTER_ENDPOINT and connection settings.")
        return 1
    finally:
        if client is not None:
            client.close()


if __name__ == "__main__":
    raise SystemExit(main())
