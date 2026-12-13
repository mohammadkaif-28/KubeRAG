"""Community Cloud entrypoint. Keep provider credentials in Streamlit Secrets."""
import os
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from community.runtime import boot
from ui.chat import render

required = ("GEMINI_API_KEY", "QDRANT_CLUSTER_ENDPOINT", "QDRANT_API_KEY")
try:
    missing = [name for name in required if not str(st.secrets.get(name, "")).strip()]
except FileNotFoundError:
    missing = required
if missing:
    st.error("Configure Streamlit Secrets and reboot. Missing: " + ", ".join(missing))
    st.stop()


@st.cache_resource(show_spinner="Starting KubeRAG...", validate=lambda result: result[2].is_alive())
def backend():
    for name in required:
        os.environ[name] = st.secrets[name]
    return boot()


url, key, _ = backend()
render(cloud=True, local_api=(url, key))
