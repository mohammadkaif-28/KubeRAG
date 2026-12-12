import streamlit as st


def header(label):
    st.html("""
    <style>
    .kr-brand {display:flex;align-items:center;gap:12px;font-size:22px;
      font-weight:750;letter-spacing:-.8px;margin-bottom:12px}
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
    <div class="kr-brand"><svg aria-hidden="true" width="40" height="42" viewBox="0 0 40 42">
    <path fill="#2964eb" d="M20 0 36 8 40 25 29 40 11 40 0 25 4 8Z"/>
    <path d="M12 11V30M13 22L27 11M18 18L28 30" stroke="white" stroke-width="3" fill="none"/>
    <g fill="#baf5ff"><circle cx="27" cy="11" r="3"/><circle cx="28" cy="30" r="3"/>
    <circle cx="12" cy="22" r="3"/></g></svg>KubeRAG<small>""" + label + "</small></div>")
