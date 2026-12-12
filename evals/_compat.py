"""Bridge removed Community Vertex imports required by Ragas 0.4.2.

Use the installed official integration, never placeholder model classes.
Remove this bridge when the pinned Ragas release stops importing these paths.
"""
import importlib.util
import sys
from types import ModuleType


def ensure_ragas_vertex_imports():
    aliases = {
        "langchain_community.chat_models.vertexai": ("ChatVertexAI",),
        "langchain_community.llms.vertexai": ("VertexAI", "VertexAIModelGarden"),
    }
    for path, names in aliases.items():
        if path in sys.modules or importlib.util.find_spec(path) is not None:
            continue
        import langchain_google_vertexai as vertex

        module = ModuleType(path)
        module.__doc__ = "Compatibility exports from langchain_google_vertexai."
        for name in names:
            setattr(module, name, getattr(vertex, name))
        sys.modules[path] = module
