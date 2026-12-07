"""DocTamper AI - simple one-page interface.

Run:  streamlit run app_simple.py
Left: upload.  Top: verdict + 3 numbers.  Below: original, heatmap, mask, overlay.
Uses exactly the same models and pipeline as the full app.
"""
import streamlit as st
from PIL import Image

from services.pipeline import analyze
from services.preprocessing import InputError, load_input
from services.visualization import heatmap_image, mask_image, overlay_image, resize_mask
from ui.state import get_models

st.set_page_config(page_title="DocTamper AI", page_icon="🛡️", layout="wide")

with st.sidebar:
    st.markdown("### ⚙️ Control Panel")
    up = st.file_uploader("Upload document (PNG / JPG / PDF)", type=["png", "jpg", "jpeg", "webp", "tif", "tiff", "pdf"])
    declaration = st.selectbox("Document type", ["scanned", "photographed", "pdf"], index=0,
                               help="Tell the app this is a document so it is not rejected by screening.")
    mode = st.radio("Mode", ["tiled", "resize"], index=0, help="tiled is more accurate for large pages")
    st.divider()
    st.caption("Developed by Tanmay Madan")

st.title("🛡️ DocTamper: Document Forgery & Tampering Detection")
st.caption("Document forgery detection and tampering localization  |  github.com/tanmay-madan/DocTamper-AI")

casia, localizer, errors = get_models()
if errors or localizer is None:
    st.error(f"Model files are missing or failed to load: {errors}")
    st.stop()

if up is None:
    st.info("Upload a document image in the left panel to start.")
    st.stop()

try:
    loaded = load_input(up.getvalue(), up.name)
except InputError as e:
    st.error(str(e)); st.stop()

with st.spinner("Analysing..."):
    rec = analyze(loaded, casia, localizer, declaration=declaration, mode=mode)

stats = rec.stats()
pv = rec.patch_verdict
kind = rec.verdict_kind

c1, c2, c3, c4 = st.columns(4)
c1.caption("Document Verdict")
icon = {"tampered": "⚠️ ", "authentic": "✅ ", "unvalidated": "❔ "}.get(kind, "")
c1.markdown(f"#### {icon}{rec.verdict.upper()}")
c2.metric("Tamper Score", f"{pv.score * 100:.1f} %" if pv else "n/a")
c3.metric("Verdict Threshold", f"{pv.threshold * 100:.1f} %" if pv else "n/a")
c4.metric("Altered Area", f"{stats['altered_area_percent']:.2f} %")

if kind == "unvalidated":
    st.warning("This input may not be a document, so no verdict is given. Choose the right document type on the left if it is one.")

if rec.caution:
    st.warning(rec.caution)

st.divider()
st.subheader("Forensic Breakdown")
img = rec.display_image.convert("RGB")
prob = rec.prob
mask = rec.raw_mask()
w, h = img.size
m_img = Image.fromarray(resize_mask(mask, (w, h)) * 255).convert("RGB")

cols = st.columns(4)
panels = [("1. Original Document", img, "As uploaded"),
          ("2. Probability Heatmap", heatmap_image(prob).resize((w, h)), "Brighter = more likely edited"),
          ("3. Tampering Mask", m_img, "White = detected edited pixels"),
          ("4. Overlay", overlay_image(img, prob, mask=mask), "Red outline = edited regions")]
for col, (title, im, note) in zip(cols, panels):
    col.markdown(f"**{title}**")
    col.image(im, use_container_width=True)
    col.caption(note)

st.caption("Decision support only, not legal proof. Accuracy was measured on DocTamper data; other document types may differ.")
