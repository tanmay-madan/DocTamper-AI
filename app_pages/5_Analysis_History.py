import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import settings
from services.metrics import session_summary
from services.visualization import styled
from ui.components import footer, metric_row, page_header, section
from ui.state import init_state

init_state()

page_header("🗂️", "Analysis History",
            "Analyses from this browser session only. Nothing is written to disk unless you opt in (sidebar).")

hist = st.session_state.history
if not hist:
    st.info("No analyses yet in this session.")
    footer()
    st.stop()

s = session_summary(hist)
metric_row([
    ("Analyses", str(s["documents"]), "this session", "blue"),
    ("Suspicious", str(s["suspicious"]), "DocTamper verdict", "red"),
    ("No evidence", str(s["no_evidence"]), "DocTamper verdict", "green"),
    ("Outside domain", str(s["unvalidated"]), "screening", "amber"),
    ("Avg. time", f"{s['avg_inference_ms'] / 1000:.2f}s", f"avg area {s['avg_area']:.2f}%", "cyan"),
])

df = pd.DataFrame(hist).iloc[::-1].reset_index(drop=True)
df["reopenable"] = df["report_id"].isin(st.session_state.records)
section("All analyses")
st.dataframe(
    df[["timestamp", "filename", "doc_verdict", "verdict_score", "casia_class", "casia_score", "domain_status", "altered_area_percent",
        "localization_mode", "total_ms", "report_id", "reopenable"]],
    hide_index=True, width="stretch",
    column_config={
        "doc_verdict": "Verdict", "verdict_score": st.column_config.NumberColumn("Verdict score", format="%.3f"),
        "casia_class": "CASIA (suppl.)", "casia_score": st.column_config.NumberColumn("CASIA score", format="%.3f"),
        "domain_status": "Domain", "altered_area_percent": st.column_config.NumberColumn("Altered area %", format="%.2f"),
        "localization_mode": "Mode", "total_ms": st.column_config.NumberColumn("Inference (ms)", format="%.0f"),
        "reopenable": st.column_config.CheckboxColumn("In memory"),
    },
)
st.download_button("Download history (CSV)", df.drop(columns=["reopenable"]).to_csv(index=False).encode(),
                   "doctamper_session_history.csv", "text/csv", on_click="ignore", icon="⬇️")

section("Reopen a previous result")
avail = [r for r in df["report_id"] if r in st.session_state.records]
if avail:
    c1, c2, c3 = st.columns([2, 1, 1])
    pick = c1.selectbox("Analysis", avail, label_visibility="collapsed",
                        format_func=lambda i: f"{i} · {st.session_state.records[i].input_info['filename']}")
    if c2.button("Open in Document Analysis", icon="🔍", width="stretch"):
        st.session_state.current_id = pick
        st.switch_page("app_pages/2_Document_Analysis.py")
    if c3.button("Open in Localization Studio", icon="🎯", width="stretch"):
        st.session_state.current_id = pick
        st.switch_page("app_pages/3_Localization_Studio.py")
else:
    st.caption("Image data for older analyses was released from memory.")

section("Session analytics")
a, b = st.columns(2)
chron = df.iloc[::-1]
with a:
    counts = chron["doc_verdict"].value_counts()
    palette = {"Suspicious": settings.COLORS["red"], "No evidence of tampering": settings.COLORS["green"],
               "Unvalidated input": settings.COLORS["amber"]}
    fig = go.Figure(go.Pie(labels=counts.index, values=counts.values, hole=.55,
                           marker_colors=[palette.get(l, "#94A3B8") for l in counts.index]))
    st.plotly_chart(styled(fig, "Document verdicts", 320), width="stretch")
with b:
    fig = go.Figure(go.Scatter(x=list(range(1, len(chron) + 1)), y=chron["total_ms"] / 1000, mode="lines+markers",
                               line=dict(color=settings.COLORS["cyan"], width=2.5),
                               text=chron["filename"], hovertemplate="#%{x} %{text}<br>%{y:.2f}s<extra></extra>"))
    fig.update_xaxes(title="Analysis #"); fig.update_yaxes(title="Seconds")
    st.plotly_chart(styled(fig, "Inference time per analysis", 320), width="stretch")

if st.button("Clear session history", icon="🗑️"):
    st.session_state.history = []
    st.session_state.records = {}
    st.session_state.current_id = None
    st.rerun()
footer()
