"""Result rendering + downloads shared by Analysis, Studio and History pages."""
from __future__ import annotations

import streamlit as st

from config import settings
from services.postprocessing import PostProcessConfig
from services.report_generator import full_resolution_png, generate_pdf_report, json_bytes, render_outputs
from services.visualization import class_score_bar, tile_probability_figure, verdict_tiles_image
from ui.components import banner, caption, doc_verdict_card, metric_row, section, verdict_card
from ui.state import maybe_save_report


def _png(rec, kind: str, t: float, alpha: float = 0.45, colormap: str = "TURBO") -> bytes:
    """Memoised full-resolution PNG export (avoids re-encoding on every rerun)."""
    if "_png_cache" not in st.session_state:
        st.session_state["_png_cache"] = {}
    cache = st.session_state["_png_cache"]
    k = (rec.report_id, kind, round(t, 4), round(alpha, 3), colormap)
    if k not in cache:
        if len(cache) > 24:
            cache.clear()
        cache[k] = full_resolution_png(rec, kind, t, alpha, colormap)
    return cache[k]


def _stem(rec) -> str:
    name = rec.input_info["filename"].rsplit(".", 1)[0][:40]
    return f"{rec.report_id}_{name}"


def download_panel(rec, threshold: float | None = None, alpha: float = 0.45, colormap: str = "TURBO",
                   pp: PostProcessConfig | None = None, key: str = "dl") -> None:
    t = rec.threshold if threshold is None else threshold
    section("Downloads")
    st.caption(
        f"Exports use threshold {t:.2f}, opacity {alpha:.2f}, colormap {colormap}. PNGs are at the analysis "
        f"resolution ({rec.work_image.width}×{rec.work_image.height}) and aligned 1:1 with the probability map."
    )
    stem = _stem(rec)
    c = st.columns(5)
    with c[0]:
        sig = (round(t, 4), round(alpha, 3), colormap, str(pp.to_dict() if pp else None))
        if st.button("Build PDF report", key=f"{key}_pdf_build", icon="📄", width="stretch"):
            with st.spinner("Generating PDF report..."):
                pdf = generate_pdf_report(rec, t, alpha, colormap, pp)
                st.session_state[f"{key}_pdf"] = (sig, pdf)
                saved = maybe_save_report(f"{stem}.pdf", pdf)
                if saved:
                    st.toast(f"Saved to {saved}")
        cached = st.session_state.get(f"{key}_pdf")
        if cached and cached[0] == sig:
            st.download_button("Download PDF", cached[1], f"{stem}_report.pdf",
                               "application/pdf", key=f"{key}_pdf_dl", on_click="ignore", width="stretch",
                               type="primary")
    with c[1]:
        st.download_button("Binary mask PNG", _png(rec, "mask", t), f"{stem}_mask.png",
                           "image/png", key=f"{key}_mask", on_click="ignore", width="stretch", icon="⬛")
    with c[2]:
        st.download_button("Heatmap PNG", _png(rec, "heatmap", t, colormap=colormap),
                           f"{stem}_heatmap.png", "image/png", key=f"{key}_heat", on_click="ignore",
                           width="stretch", icon="🌡️")
    with c[3]:
        st.download_button("Overlay PNG", _png(rec, "overlay", t, alpha, colormap),
                           f"{stem}_overlay.png", "image/png", key=f"{key}_over", on_click="ignore",
                           width="stretch", icon="🖼️")
    with c[4]:
        data = json_bytes(rec, t, pp)
        if st.download_button("JSON results", data, f"{stem}_results.json", "application/json",
                              key=f"{key}_json", width="stretch", icon="🧾"):
            maybe_save_report(f"{stem}.json", data)


def render_result(rec, alpha: float = 0.45, key: str = "res") -> None:
    v = rec.validation
    ver = rec.model_info["doctamper"]["version"].upper()
    if v.status != "in_domain":
        banner(settings.DOMAIN_WARNING, "warn")

    # ---------------- 1. document verdict (DocTamper) ----------------
    section(f"Document verdict · DocTamper {ver}")
    pv = rec.patch_verdict
    a, b = st.columns([1, 1.4])
    with a:
        doc_verdict_card(rec)
        if rec.caution:
            st.warning(rec.caution)
    with b:
        if pv is not None:
            st.image(verdict_tiles_image(rec.display_image, pv.tile_probs, pv.tile_size, rec.work_image.size,
                                         pv.threshold), width="stretch")
            caption(f"{pv.tile_size}px verdict tiles · red = flagged (≥ {pv.threshold:.3f})")
        else:
            banner("DocTamper V1 has no verdict head, so no calibrated yes/no answer is given. Train and install V2 "
                   "(kaggle/DocTamperAI_V2_Training.ipynb) to enable it.", "info", "ℹ️")
    if pv is not None:
        with st.expander("Tile probabilities"):
            st.plotly_chart(tile_probability_figure(pv.tile_probs, pv.threshold), width="stretch", key=f"{key}_tiles")

    # ---------------- 2. localization ----------------
    section(f"Pixel-level localization · DocTamper {ver}")
    s = rec.stats()
    metric_row([
        ("Altered area", f"{s['altered_area_percent']:.2f}%", f"{s['altered_pixels']:,} / {s['total_pixels']:,} px", "red"),
        ("Threshold", f"{s['threshold']:.2f}", "validation-selected", "amber"),
        ("Max probability", f"{s['max_probability']:.3f}", f"min {s['min_probability']:.3f}", "violet"),
        ("Mean probability", f"{s['mean_probability']:.3f}", f"median {s['median_probability']:.3f}", "cyan"),
        ("Inference", f"{(rec.timings_ms['localization'] + rec.timings_ms.get('verdict', 0)) / 1000:.2f}s",
         f"{rec.localization_mode} · {rec.localization_tiles} tile(s)", "blue"),
    ])
    st.write("")
    imgs = render_outputs(rec, alpha=alpha)
    cols = st.columns(4)
    for col, (k, label) in zip(cols, [("original", "Original document"), ("mask", "Predicted binary mask (raw)"),
                                      ("heatmap", "Probability heatmap (TURBO)"), ("overlay", "Heatmap overlay")]):
        with col:
            st.image(imgs[k], width="stretch")
            caption(label)
    st.caption("Heatmap colours use a fixed 0–1 scale (blue = low, red = high). White outlines on the overlay mark "
               "the thresholded mask. Use the Localization Studio for threshold, opacity and post-processing controls.")

    # ---------------- 3. supplementary CASIA ----------------
    with st.expander("Supplementary · CASIA image-level score (natural-photo model)"):
        c1, c2 = st.columns([1, 1.4])
        with c1:
            verdict_card(rec)
            st.caption("CASIA was trained on natural photographs (CASIA v1/v2), not documents, and its data has a "
                       "compression-format shortcut. Shown for comparison only; it does not drive the verdict.")
        with c2:
            st.plotly_chart(class_score_bar(rec.classification.scores), width="stretch", key=f"{key}_bar")
        e1, e2 = st.columns([1, 1])
        with e1:
            ela = rec.classification.ela_image
            st.image(ela if max(ela.size) <= 2000 else ela.resize(rec.display_image.size), width="stretch")
            caption("Enhanced ELA image (JPEG q=90, scaled to max difference = 255)")
        with e2:
            st.json(rec.classification.to_dict())

    with st.expander("Technical observations", expanded=True):
        for o in rec.observations:
            st.markdown(f"- {o}")
    with st.expander("Document screening details"):
        st.markdown(f"**Status:** {v.label}  ·  **Declared:** {v.to_dict()['user_declaration']}")
        st.caption(v.to_dict()["method"])
        for r in v.reasons:
            st.markdown(f"- {r}")
        st.json(v.features)
    with st.expander("Input details and timings"):
        x, y = st.columns(2)
        x.json(rec.input_info)
        y.json({k: round(t, 1) for k, t in rec.timings_ms.items()})
        for n in rec.input_notes:
            st.caption(n)
    download_panel(rec, alpha=alpha, key=key)
