import hashlib

import streamlit as st

from config import settings
from services.document_validation import DECLARATIONS, validate_document
from services.pipeline import analyze
from services.preprocessing import InputError, downscale_for_display, load_input, pdf_page_count
from ui.components import banner, caption, footer, page_header, section, status_chip
from ui.results import render_result
from ui.state import add_record, current_record, get_models
from ui.state import init_state

init_state()

page_header("🔍", "Document Analysis",
            "Upload a document to run CASIA classification and DocTamper pixel-level localization.")
casia, doc, errors = get_models()
if errors:
    banner("One or more models failed to load; analysis is disabled. See the sidebar for details.", "err", "⛔")

uploaded = st.file_uploader(
    "Drag and drop a document image or PDF",
    type=settings.SUPPORTED_EXTENSIONS,
    accept_multiple_files=False,
    help=f"PNG, JPG, JPEG, WEBP, TIFF or PDF · up to {settings.MAX_UPLOAD_MB} MB",
)

if uploaded is not None:
    data = uploaded.getvalue()
    digest = hashlib.sha256(data).hexdigest()
    page_idx = 0
    if uploaded.name.lower().endswith(".pdf"):
        try:
            n_pages = pdf_page_count(data)
            if n_pages > 1:
                page_idx = st.number_input(f"PDF page to analyse (1–{min(n_pages, settings.MAX_PDF_PAGES)})", 1,
                                           min(n_pages, settings.MAX_PDF_PAGES), 1) - 1
        except InputError as exc:
            banner(str(exc), "err", "⛔")
            st.stop()

    try:
        loaded = load_input(data, uploaded.name, pdf_page=page_idx)
    except InputError as exc:
        banner(f"Cannot analyse this file: {exc}", "err", "⛔")
        st.stop()

    section("Input preview")
    left, right = st.columns([1.2, 1])
    with left:
        st.image(downscale_for_display(loaded.image, 1200), width="stretch")
        caption(f"{loaded.filename}")
    with right:
        info = loaded.info()
        st.markdown(
            f"""<div class="dt-card"><h4>File information</h4>
            <p class="muted">Format: <b>{info['format']}</b> ({info['compression']})<br>
            Dimensions: <b>{info['width']} × {info['height']}</b> px ({info['megapixels']} MP)<br>
            File size: <b>{info['size_kb']} KB</b> · original mode {info['original_mode']}
            {'<br>PDF page: <b>' + str(info['pdf_page']) + ' / ' + str(info['pdf_page_count']) + '</b>' if info['pdf_page'] else ''}</p>
            <p class="dt-mono">sha256 {digest[:24]}…</p></div>""",
            unsafe_allow_html=True,
        )
        for n in loaded.notes:
            st.caption("ℹ️ " + n)

        st.write("")
        default_decl = "pdf" if loaded.is_pdf else "unknown"
        declaration = st.selectbox(
            "What is this input?", list(DECLARATIONS), index=list(DECLARATIONS).index(default_decl),
            format_func=DECLARATIONS.get,
            help="Used with the image screening to decide whether results can be shown as document forensics.",
        )
        v = validate_document(loaded.image, declaration)
        kind = {"in_domain": "ok", "uncertain": "warn", "out_of_domain": "err"}[v.status]
        st.markdown("**Document screening:** " + status_chip(v.label, kind), unsafe_allow_html=True)
        with st.expander("Why?"):
            for r in v.reasons:
                st.markdown(f"- {r}")
            st.caption("Heuristic screening only (not a trained document classifier, not validated). "
                       "It decides whether the out-of-domain warning is shown.")
        if v.status != "in_domain":
            banner(settings.DOMAIN_WARNING, "warn")

        modes = ["tiled", "resize"] if doc is not None and doc.config.default_mode == "tiled" else ["resize", "tiled"]
        mode = st.radio(
            "Localization mode", modes, horizontal=True,
            format_func={"resize": "Resize to 512×512 (fast preview)",
                         "tiled": "Tiled 512×512 at native resolution (recommended)"}.get,
            help="Tiled keeps the original pixel scale, matching how the 512×512 training images were seen, and "
                 "keeps JPEG traces intact (needed by V2). Resize squeezes the whole page into 512×512: faster, "
                 "but small edits and compression traces are lost. The V2 verdict always uses native-scale tiles.",
        )
        if mode == "tiled" and casia is not None and casia.device.type == "cpu":
            n_tiles = max(1, round(loaded.width / 448)) * max(1, round(loaded.height / 448))
            st.caption(f"≈{n_tiles} tiles on CPU, roughly {n_tiles * 0.7:.0f}s.")

        run = st.button("Analyze document", type="primary", icon="🚀", width="stretch", disabled=bool(errors))

    if run:
        try:
            with st.status("Running analysis...", expanded=False) as status:
                st.write("Document screening, CASIA classification (RGB + ELA), DocTamper localization...")
                rec = analyze(loaded, casia, doc, declaration=declaration, mode=mode)
                status.update(label=f"Analysis complete in {rec.timings_ms['total'] / 1000:.2f}s", state="complete")
            add_record(rec)
            for k in list(st.session_state):
                if str(k).startswith("an_") and str(k).endswith("_pdf"):
                    del st.session_state[k]
        except Exception as exc:  # surfaced to the user, never silently swallowed
            banner(f"Analysis failed: {exc}", "err", "⛔")
            st.stop()

rec = current_record()
if rec is not None:
    st.divider()
    st.markdown(f"#### Results · `{rec.report_id}` · {rec.input_info['filename']}")
    alpha = st.slider("Overlay opacity", 0.0, 1.0, 0.45, 0.05, key="an_alpha")
    render_result(rec, alpha=alpha, key=f"an_{rec.report_id}")
    st.page_link("app_pages/3_Localization_Studio.py", label="Open in Localization Studio →", icon="🎯")
elif uploaded is None:
    banner("Upload a scanned document, a photo of a document or a PDF page to begin. Supported: "
           + ", ".join(settings.SUPPORTED_EXTENSIONS).upper() + ".", "info", "ℹ️")
footer()
