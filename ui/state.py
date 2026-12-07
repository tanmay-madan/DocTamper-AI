"""Session state + cached model loading (models load once per server process)."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from config import settings
from services.classification import CasiaClassifier
from services.device import get_device
from services.localization import DocTamperLocalizer

MAX_RECORDS_IN_MEMORY = 25  # older results keep their history row but drop image data


@st.cache_resource(show_spinner="Loading CASIA Dual-Stream CNN...")
def load_casia() -> CasiaClassifier:
    return CasiaClassifier(device=get_device())


@st.cache_resource(show_spinner="Loading DocTamper ResNet34 U-Net...")
def load_doctamper() -> DocTamperLocalizer:
    return DocTamperLocalizer(device=get_device())


def get_models() -> tuple[CasiaClassifier | None, DocTamperLocalizer | None, dict]:
    errors = {}
    casia = doc = None
    try:
        casia = load_casia()
    except Exception as exc:
        errors["casia"] = str(exc)
    try:
        doc = load_doctamper()
    except Exception as exc:
        errors["doctamper"] = str(exc)
    return casia, doc, errors


def init_state() -> None:
    defaults = {
        "records": {},                 # report_id -> AnalysisRecord
        "history": [],                 # list of history rows (dicts)
        "current_id": None,
        "save_reports_consent": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def add_record(rec) -> None:
    init_state()
    ss = st.session_state
    ss.records[rec.report_id] = rec
    ss.history.append(rec.history_row())
    ss.current_id = rec.report_id
    # bound memory use: forget image data of the oldest analyses
    if len(ss.records) > MAX_RECORDS_IN_MEMORY:
        for rid in list(ss.records)[: len(ss.records) - MAX_RECORDS_IN_MEMORY]:
            del ss.records[rid]


def current_record():
    init_state()
    ss = st.session_state
    return ss.records.get(ss.current_id) if ss.current_id else None


def maybe_save_report(name: str, data: bytes) -> Path | None:
    """Writes to reports/ ONLY when the user has explicitly opted in (sidebar toggle)."""
    if not st.session_state.get("save_reports_consent"):
        return None
    settings.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = settings.REPORTS_DIR / name
    path.write_bytes(data)
    return path
