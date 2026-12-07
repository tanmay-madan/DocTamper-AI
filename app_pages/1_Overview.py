import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import settings
from config.model_config import CASIA, get_doctamper_config
from services.metrics import casia_metrics, doctamper_metrics, doctamper_verdict, session_summary
from services.visualization import styled
from ui.components import card, footer, metric_row, pipeline_diagram, section, status_chip
from ui.state import get_models
from ui.state import init_state

init_state()

casia, doc, errors = get_models()
cfg = get_doctamper_config()
cm = casia_metrics()
dm = doctamper_metrics()
test = dm.get("held_out_test_metrics", {})
vt = (doctamper_verdict() or {}).get("test", {})

st.markdown(
    f"""<div class="dt-hero">
    <span class="dt-pill">Academic project</span><span class="dt-pill">PyTorch</span><span class="dt-pill">Streamlit</span>
    <h1>{settings.APP_NAME}</h1>
    <div class="tag">{settings.APP_TAGLINE}</div>
    <p>The primary model is a <b>DocTamper ResNet34 U-Net</b> trained on document images: it produces a pixel-level
    probability map that localizes suspicious regions and, from V2, a calibrated document verdict from a patch
    classification head. A <b>CASIA Dual-Stream CNN</b> (RGB + Error Level Analysis, trained on natural photos) is kept
    as a supplementary score. Every number on this dashboard comes from the trained checkpoints, their
    exported metrics, or analyses you run in this session.</p></div>""",
    unsafe_allow_html=True,
)

section("Model status")
c1, c2 = st.columns(2)
with c1:
    if casia:
        i = casia.info()
        body = (status_chip("Loaded · strict state-dict match", "ok")
                + f"""<p class="muted" style="margin-top:10px">{i['architecture']} · {i['parameters']:,} parameters ·
                epoch {i['checkpoint_epoch']} · input {i['input_size']} RGB + ELA (q={i['ela_quality']}) ·
                device {i['device']}</p><p class="dt-mono">{i['checkpoint']} · sha256 {i['checkpoint_sha256']}…</p>""")
    else:
        body = status_chip("Not loaded", "err") + f"<p class='muted'>{errors.get('casia', '')}</p>"
    card(f"Supplementary · {CASIA.name}", body)
with c2:
    if doc:
        i = doc.info()
        body = (status_chip(f"Loaded · {cfg.version.upper()} · strict state-dict match", "ok")
                + f"""<p class="muted" style="margin-top:10px">{i['architecture']} · {i['parameters']:,} parameters ·
                checkpoint {i['checkpoint_epoch']} · input {i['input_size']} · {i['normalization']} ·
                threshold {i['threshold']:.2f} · device {i['device']}</p>
                <p class="dt-mono">{i['checkpoint']} · sha256 {i['checkpoint_sha256']}…</p>""")
    else:
        body = status_chip("Not loaded", "err") + f"<p class='muted'>{errors.get('doctamper', '')}</p>"
    card(f"Primary · {cfg.name}", body)

section("Verified held-out test metrics")
tiles = [
    (f"DocTamper {cfg.version.upper()} Dice", f"{test.get('test_dice', 0) * 100:.2f}%", f"test · n={test.get('test_samples', 0):,} · t={test.get('threshold')}", "violet"),
    (f"DocTamper {cfg.version.upper()} IoU", f"{test.get('test_iou', 0) * 100:.2f}%", f"test · n={test.get('test_samples', 0):,}", "violet"),
]
if vt.get("accuracy") is not None:
    tiles += [("Verdict accuracy", f"{vt['accuracy'] * 100:.2f}%", f"test patches · n={vt.get('n', 0):,}", "green"),
              ("Verdict ROC-AUC", f"{vt['auc'] * 100:.2f}%", "test patches", "cyan")]
tiles += [("CASIA accuracy", f"{cm.get('test_accuracy', 0) * 100:.2f}%", "photos (CASIA test) · n=2,004", "blue")]
metric_row(tiles)
st.caption(f"Sources: `{cm['source']}`, `{dm['source']}` (recovery ZIPs). See Model Performance for the full breakdown.")

section("This session")
s = session_summary(st.session_state.history)
metric_row([
    ("Documents analysed", str(s["documents"]), "current browser session", "blue"),
    ("Suspicious", str(s["suspicious"]), "DocTamper verdict", "red"),
    ("No evidence", str(s["no_evidence"]), "DocTamper verdict", "green"),
    ("Outside validated domain", str(s["unvalidated"]), "flagged by screening", "amber"),
    ("Avg. inference time", f"{s['avg_inference_ms'] / 1000:.2f}s" if s["avg_inference_ms"] else "–", "end-to-end", "cyan"),
])
if st.session_state.history:
    df = pd.DataFrame(st.session_state.history)
    a, b = st.columns([1.3, 1])
    with a:
        fig = go.Figure(go.Bar(x=df["filename"].str.slice(0, 22) + "<br>" + df["timestamp"].str.slice(11, 19),
                               y=df["altered_area_percent"], marker_color=settings.COLORS["cyan"],
                               hovertemplate="%{x}<br>altered area %{y:.2f}%<extra></extra>"))
        fig.update_yaxes(title="Altered area (%)")
        fig.update_layout(bargap=0.6 if len(df) < 4 else 0.25)
        st.plotly_chart(styled(fig, "Altered area per analysis", 320), width="stretch")
    with b:
        st.markdown("**Recent analyses**")
        st.dataframe(
            df[["timestamp", "filename", "doc_verdict", "domain_status", "altered_area_percent"]].tail(6).iloc[::-1],
            hide_index=True, width="stretch",
            column_config={"altered_area_percent": st.column_config.NumberColumn("area %", format="%.2f"),
                           "doc_verdict": "verdict", "domain_status": "domain"},
        )
else:
    st.info("No analyses yet. Open **Document Analysis** to upload a document; session statistics appear here.")

section("Detection pipeline")
pipeline_diagram()
footer()
