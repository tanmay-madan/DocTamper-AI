"""DocTamper AI - Streamlit entry point.  Run:  streamlit run app.py"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from config import settings  # noqa: E402
from config.model_config import get_doctamper_config  # noqa: E402
from ui.components import load_css, status_chip  # noqa: E402
from ui.state import get_models, init_state  # noqa: E402

st.set_page_config(
    page_title=f"{settings.APP_NAME} | Document Forgery Detection",
    page_icon=str(settings.ASSETS_DIR / "logo.png"),
    layout="wide",
    initial_sidebar_state="expanded",
)
load_css()
init_state()

pages = [
    st.Page("app_pages/1_Overview.py", title="Overview", icon="🏠", default=True),
    st.Page("app_pages/2_Document_Analysis.py", title="Document Analysis", icon="🔍"),
    st.Page("app_pages/3_Localization_Studio.py", title="Localization Studio", icon="🎯"),
    st.Page("app_pages/4_Model_Performance.py", title="Model Performance", icon="📊"),
    st.Page("app_pages/5_Analysis_History.py", title="Analysis History", icon="🗂️"),
    st.Page("app_pages/6_About.py", title="About & Methodology", icon="📘"),
]
nav = st.navigation(pages)

with st.sidebar:
    st.logo(str(settings.ASSETS_DIR / "logo.png"), size="large")
    st.markdown(f"### {settings.APP_NAME}")
    st.caption(settings.APP_TAGLINE)
    casia, doc, errors = get_models()
    st.markdown("**Model status**")
    st.markdown(status_chip("CASIA classifier ready", "ok") if casia else status_chip("CASIA failed to load", "err"),
                unsafe_allow_html=True)
    cfg = get_doctamper_config()
    st.markdown(status_chip(f"DocTamper {cfg.version.upper()} ready", "ok") if doc
                else status_chip("DocTamper failed to load", "err"), unsafe_allow_html=True)
    if casia:
        st.caption(f"Device: {casia.device}")
    for name, err in errors.items():
        st.error(f"{name}: {err}")
    st.divider()
    st.session_state.save_reports_consent = st.toggle(
        "Save generated reports to server disk",
        value=st.session_state.get("save_reports_consent", False),
        help="Off by default. When on, PDF/JSON reports you download are also written to the reports/ folder "
             "on the machine running the app. Uploaded files are never stored otherwise.",
    )
    st.caption(f"Analyses this session: {len(st.session_state.history)}")

nav.run()
