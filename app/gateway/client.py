import logfire
import litellm
from litellm import Router
from litellm.caching.caching import Cache
from langchain_litellm import ChatLiteLLMRouter

from app.config import settings

# Global aur Router dono level par unsupported params (temperature etc.) drop karein
litellm.drop_params = True

# In-memory cache
litellm.cache = Cache(type="local")

MODEL_LIST = [
    {
        "model_name": "primary-rag",
        "litellm_params": {
            "model": "gemini/gemini-3.5-flash-lite",
            "api_key": settings.GEMINI_API_KEY,
            "drop_params": True,
        },
    },
]

gateway_router = Router(
    model_list=MODEL_LIST,
    # Retrying the same model/key under a second alias is not a fallback.
    num_retries=0,
    timeout=30,
    allowed_fails=1,
    cooldown_time=60,
    cache_responses=True,
)


def get_langchain_llm(feature: str = "rag", temperature: float = 0) -> ChatLiteLLMRouter:
    logfire.info("Initializing LiteLLM gateway client", feature=feature)
    return ChatLiteLLMRouter(
        router=gateway_router,
        model="primary-rag",
        temperature=temperature,
        timeout=30,
        max_retries=0,
    )


def gateway_completion(messages: list[dict], feature: str = "rag", temperature: float = 0):
    return gateway_router.completion(
        model="primary-rag",
        messages=messages,
        timeout=30,
        num_retries=0,
        temperature=temperature,
        metadata={"feature": feature, "environment": "production"},
    )


def extract_cache_status(response) -> str:
    hidden_params = getattr(response, "_hidden_params", {}) or {}
    if hidden_params.get("cache_hit"):
        return "HIT"
    return "MISS"
