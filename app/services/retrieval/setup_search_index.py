"""Add the text index needed for technical-identifier candidate lookup.
Existing document points and vectors are preserved.
Run: python -m app.services.retrieval.setup_search_index
"""
from qdrant_client import models
from app.config import settings
from app.services.retrieval.qdrant_connection import get_qdrant_client


def main():
    client = get_qdrant_client()
    info = client.get_collection(settings.QDRANT_COLLECTION)
    if 'text' in info.payload_schema:
        print('Text payload index already exists; left unchanged.')
        return
    client.create_payload_index(
        collection_name=settings.QDRANT_COLLECTION,
        field_name='text',
        field_schema=models.TextIndexParams(type='text', tokenizer=models.TokenizerType.WHITESPACE, lowercase=True),
        wait=True,
    )
    assert 'text' in client.get_collection(settings.QDRANT_COLLECTION).payload_schema
    print('Text search index created; existing points preserved.')

if __name__ == '__main__': main()
