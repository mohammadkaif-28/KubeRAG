import streamlit as st


def header(label, *, centered=False):
    alignment = " kr-center" if centered else ""
    st.html("""
    <style>
    .kr-brand {display:flex;align-items:center;gap:12px;font-size:22px;
      font-weight:750;letter-spacing:-.8px;margin-bottom:12px}
    .kr-brand.kr-center {justify-content:center}
    .kr-mark {display:grid;place-items:center;width:39px;height:41px;
      background:linear-gradient(145deg,#488aff,#154bc9);color:white;font:800 23px system-ui;
      clip-path:polygon(50% 0,91% 20%,100% 63%,73% 100%,27% 100%,0 63%,9% 20%)}
    .kr-brand small {font-size:12px;letter-spacing:.3px;font-weight:500;
      border-left:1px solid #8495ae66;padding-left:12px;opacity:.78}
    [data-testid="stMainBlockContainer"] {padding-top:4.6rem}
    [data-testid="stChatMessage"] {border-radius:18px;padding:1rem}
    [data-testid="stChatInput"] {border-radius:18px;border:1px solid #588bdf77}
    .st-key-prompts button {min-height:108px;text-align:left;justify-content:flex-start;
      background:linear-gradient(125deg,#408aff10,transparent);border-radius:16px;padding:16px}
    .st-key-prompts button:hover {border-color:#4688ff;color:inherit;background:#4688ff18}
    .st-key-prompts button span[data-testid="stIconMaterial"] {color:#528eff}
    [data-testid="stSidebar"] button[kind="primary"] {background:#245cda;border-color:#245cda;color:white}
    [data-testid="stMetric"] {border:1px solid #8195b344;border-radius:14px;padding:12px}
    @media(max-width:640px){.st-key-prompts button{min-height:60px}.kr-brand{font-size:19px}}
    </style>
    <div class="kr-brand""" + alignment + """"><span class="kr-mark" aria-hidden="true">K</span>KubeRAG<small>""" + label + "</small></div>")
