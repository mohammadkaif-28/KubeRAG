import logfire
from app.agents.state import AgentState
from app.services.retrieval.qdrant_service import search_enterprise_knowledge, search_identifier_chunks
from app.services.retrieval.ranking_service import rerank_documents

def retrieve_node(state: AgentState):
    """
    Performs vector search and semantic reranking for technical queries.
    """
    query = state["current_query"]
    
    
    # Standard Retrieval Logic
    with logfire.span("🔍 Knowledge Retrieval"):
        logfire.info(f"Searching Qdrant for: {query}")
        raw_results = search_enterprise_knowledge(query, limit=15)
        logfire.info(f"Retrieved {len(raw_results)} candidates from Vector DB")
        
        try:
            raw_results += search_identifier_chunks(query)
        except Exception:
            logfire.warning("Identifier lookup unavailable; using vector candidates")
        doc_contents = list(dict.fromkeys(doc['content'] for doc in raw_results))
        
        with logfire.span("⚖️ Semantic Reranking"):
            reranked_contents = rerank_documents(query, doc_contents, top_n=5)
            logfire.info("Reranking complete", kept_chunks=len(reranked_contents))
            
        formatted_docs = [f"CONTENT: {doc}" for doc in reranked_contents]
    
    return {
        "documents": formatted_docs,
        "status": "Found technical context." if formatted_docs else "no_context",
        "plan": state["plan"] + [f"Context Retrieved: {len(formatted_docs)} chunks"]
    }
