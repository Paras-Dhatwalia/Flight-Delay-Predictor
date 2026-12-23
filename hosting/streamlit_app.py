"""
Streamlit entry point for the React page.

Streamlit Community Cloud only runs Streamlit apps, so this one fills the window with the
built React page (hosting/site) and answers its requests with the same functions the
FastAPI backend uses. Run from the project root:

    streamlit run hosting/streamlit_app.py
"""
from __future__ import annotations

import os
import sys
import threading
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("ARTIFACTS_DIR", str(ROOT / "backend" / "artifacts"))

from hosting.bridge import answer, warm_up  # noqa: E402  (needs ROOT on sys.path)

FULL_WINDOW = """
<style>
  [data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stStatusWidget"] { display: none; }
  html, body, .stApp { overflow: hidden; }
  iframe[title*="flight_page"] {
    position: fixed; inset: 0; z-index: 1;
    width: 100vw !important; height: 100vh !important; height: 100dvh !important;
    border: 0;
  }
  /* Streamlit fades what it is about to redraw; the page has its own loading state */
  [data-stale="true"] { opacity: 1 !important; transition: none !important; }
</style>
"""

flight_page = components.declare_component("flight_page", path=str(ROOT / "hosting" / "site"))


@st.cache_resource(show_spinner=False)
def start_loading() -> bool:
    """Once per server: load the model and forecast while the visitor fills in the form."""
    threading.Thread(target=warm_up, daemon=True).start()
    return True


st.set_page_config(page_title="Flight Delay Predictor", page_icon="✈️", layout="wide")
st.markdown(FULL_WINDOW, unsafe_allow_html=True)
start_loading()

# The page sends every request it still waits for, so one that was interrupted is picked up again
waiting = st.session_state.get("page") or []
done = st.session_state.get("replies", {})
replies = {r["id"]: done.get(r["id"]) or answer(r["path"], r["body"]) for r in waiting}
st.session_state["replies"] = replies

flight_page(replies=replies, key="page", default=None)
