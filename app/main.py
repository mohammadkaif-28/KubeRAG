# ============================================================
# CRITICAL: logfire MUST be configured before ALL other imports
# so that spans from all modules are captured from the start.
# ============================================================
import asyncio
import logfire
import os
from dotenv import load_dotenv

load_dotenv()
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
logfire.configure(token=os.getenv("LOGFIRE_TOKEN"))

# Now safe to import app modules - logfire is already active
from fastapi import FastAPI, Response, Depends
from uuid import uuid4
from time import monotonic
from app.access import Access

access = Access()
from fastapi.responses import JSONResponse
from app.agents.graph import rag_agent
from app.guardrails import initialize_rails, guard
from app.services.retrieval.errors import RetrievalUnavailableError

from pydantic import BaseModel, Field, ConfigDict
from typing import Optional
from litellm.exceptions import Timeout as LLMTimeout, RateLimitError as LLMRateLimitError


# Initialize FastAPI
app = FastAPI(
    title="KubeRAG API",
    description="Ask Kubernetes questions and inspect the retrieved passages and tool choices.",
)


@app.on_event("startup")
def startup_event():
    initialize_rails()

class QueryRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    q: str = Field(min_length=1, max_length=2000)
    thread_id: Optional[str] = Field(default=None, min_length=1, max_length=128,
                                     pattern=r"^[a-zA-Z0-9_.:-]+$")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/")
def home():
    return {"message": "KubeRAG API is live."}


@app.get("/graph", dependencies=[Depends(access.authenticate)])
def get_graph_image():
    """
    Returns the Mermaid image of the agent's workflow.
    """
    try:
        png_bytes = rag_agent.get_graph().draw_mermaid_png()
        return Response(content=png_bytes, media_type="image/png")
    except Exception as e:
        return {"error": f"Could not generate graph image: {e}"}


@app.post("/query", dependencies=[Depends(access.authenticate)])
async def query(request: QueryRequest):
    """
    Executes the LangGraph RAG flow with memory using a POST request.
    """
    thread_id = request.thread_id or uuid4().hex
    access.begin(thread_id, lambda name: rag_agent.checkpointer.delete_thread(name))
    start = monotonic()
    try:
        return await run_query(request.q, thread_id)
    finally:
        access.active.discard(thread_id)
        logfire.info("Query duration", elapsed_ms=round((monotonic() - start) * 1000))


async def run_query(q, thread_id):

    initial_state = {
        "messages": [{"role": "user", "content": q}],
        "current_query": q,
        "documents": [],
        "plan": ["Start"],
        "status": "Initializing Graph..."
    }

    # Configuration for Memory (Thread ID)
    config = {"configurable": {"thread_id": thread_id}}

    try:
        # Gate 1: NeMo Guardrails — blocks off-topic, jailbreaks, and handles dialog
        rail_action, rail_response = await asyncio.wait_for(guard(q), timeout=60)
        if rail_action != "pass":
            logfire.info("Request handled by guardrails", thread_id=thread_id)
            return {
                "question": q,
                "answer": rail_response,
                "thought_process": ["Handled by guardrails", "Retrieval: Skipped"],
                "status": "Handled by guardrails.",
                "guardrail_action": rail_action,
                "tools_called": ["guardrails"],
                "sources": []
            }

        # Gate 2: LangGraph RAG pipeline
        # Run blocking retrieval and graph nodes off the server event loop.
        final_output = await asyncio.to_thread(rag_agent.invoke, initial_state, config=config)

        return {
            "question": q,
            "answer": final_output.get("final_answer"),
            "thought_process": final_output.get("plan"),
            "status": final_output.get("status"),
            "sources": final_output.get("documents", []),
            "guardrail_action": "pass",
            "tools_called": ["direct_answer" if final_output.get("current_query") == "CONVERSATIONAL" else "retrieve_documents"]
        }
    except LLMRateLimitError:
        logfire.exception("Generation provider rate limited", thread_id=thread_id)
        return JSONResponse(status_code=429, content={
            "question": q, "answer": "The model provider is rate limited. Please wait before retrying.",
            "thought_process": ["Provider rate limit"], "status": "error", "sources": [],
        })
    except (LLMTimeout, TimeoutError):
        logfire.exception("Model request timed out", thread_id=thread_id)
        return JSONResponse(status_code=504, content={
            "question": q,
            "answer": "The model took too long to respond. Please try again shortly.",
            "thought_process": ["Model request timed out"],
            "status": "error",
            "sources": [],
        })
    except RetrievalUnavailableError:
        logfire.exception("Query failed during document retrieval", thread_id=thread_id)
        return JSONResponse(status_code=503, content={
            "question": q,
            "answer": "I couldn't access the documents right now. Please try again shortly.",
            "thought_process": ["Document retrieval failed", "Answer generation skipped"],
            "status": "error",
            "sources": [],
        })
    except Exception:
        logfire.exception("Backend execution failed", thread_id=thread_id)
        return JSONResponse(status_code=500, content={
            "question": q,
            "answer": "I apologize, but I encountered an internal error while processing your request. Please try again later.",
            "thought_process": ["Error encountered during execution."],
            "status": "error",
            "sources": []
        })
