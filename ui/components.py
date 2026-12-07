"""Reusable HTML/Streamlit UI components."""
from __future__ import annotations

import html

import streamlit as st

from config import settings


def load_css() -> None:
    css = (settings.ASSETS_DIR / "styles.css").read_text()
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def page_header(icon: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"""<div class="dt-page-title"><div class="icon">{icon}</div><h1>{html.escape(title)}</h1></div>
        <div class="dt-subtitle">{html.escape(subtitle)}</div>""",
        unsafe_allow_html=True,
    )


def section(title: str) -> None:
    st.markdown(f'<div class="dt-section">{html.escape(title)}</div>', unsafe_allow_html=True)


def metric(label: str, value: str, sub: str = "", color: str = "blue") -> None:
    st.markdown(
        f"""<div class="dt-metric {color}"><div class="label">{html.escape(label)}</div>
        <div class="value">{html.escape(value)}</div><div class="sub">{html.escape(sub)}</div></div>""",
        unsafe_allow_html=True,
    )


def metric_row(items: list[tuple]) -> None:
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        with col:
            metric(*item)


def status_chip(text: str, kind: str = "ok") -> str:
    return f'<span class="dt-status {kind}"><span class="dot"></span>{html.escape(text)}</span>'


def banner(text: str, kind: str = "warn", icon: str = "⚠️") -> None:
    st.markdown(f'<div class="dt-banner {kind}">{icon}&nbsp; {html.escape(text)}</div>', unsafe_allow_html=True)


def card(title: str, body_html: str) -> None:
    st.markdown(f'<div class="dt-card"><h4>{html.escape(title)}</h4>{body_html}</div>', unsafe_allow_html=True)


def caption(text: str) -> None:
    st.markdown(f'<div class="dt-caption">{html.escape(text)}</div>', unsafe_allow_html=True)


def verdict_card(rec) -> None:
    c = rec.classification
    kind = "tampered" if c.predicted_class == "Tampered" else "authentic"
    value = c.predicted_class
    sub = f"Softmax score {c.top_score:.3f} · margin {c.margin:.3f} · not a calibrated probability"
    st.markdown(
        f"""<div class="dt-verdict neutral"><div class="k">CASIA raw output (supplementary)</div>
        <div class="v">{html.escape(value)}</div><div class="s">{html.escape(sub)}</div></div>""",
        unsafe_allow_html=True,
    )


def doc_verdict_card(rec) -> None:
    pv = rec.patch_verdict
    kind = rec.verdict_kind
    ver = rec.model_info["doctamper"]["version"].upper()
    if kind == "unvalidated":
        extra = f"Raw verdict: {pv.label} (score {pv.score:.3f})." if pv else ""
        sub = f"{extra} Input not confirmed as a document; not presented as a forensic conclusion."
    elif pv is None:
        sub = "V1 has no verdict head. Use the heatmap and mask below as evidence of where to look."
    else:
        sub = (f"Highest tile score {pv.score:.3f} · threshold {pv.threshold:.3f} (validation) · "
               f"{pv.flagged}/{pv.tile_probs.size} tiles flagged · model score, not a guarantee")
    st.markdown(
        f"""<div class="dt-verdict {kind}"><div class="k">DocTamper {ver} document verdict</div>
        <div class="v">{html.escape(rec.verdict)}</div><div class="s">{html.escape(sub)}</div></div>""",
        unsafe_allow_html=True,
    )


def pipeline_diagram() -> None:
    st.markdown(
        """
<div class="dt-lane">Shared input stage</div>
<div class="dt-flow">
  <div class="step"><div class="t">📄 Upload</div><div class="d">PNG · JPG · WEBP · TIFF · PDF</div></div><div class="arrow">→</div>
  <div class="step"><div class="t">🧪 Decode &amp; check</div><div class="d">integrity, size, PDF render, RGB</div></div><div class="arrow">→</div>
  <div class="step"><div class="t">🛡️ Domain screening</div><div class="d">heuristics + user declaration</div></div>
</div>
<div class="dt-lane">Supplementary · CASIA Dual-Stream CNN (natural-photo model)</div>
<div class="dt-flow">
  <div class="step a"><div class="t">RGB branch</div><div class="d">224×224 · [0,1]</div></div><div class="arrow">+</div>
  <div class="step a"><div class="t">ELA branch</div><div class="d">JPEG q=90 · ×255/max · 224×224</div></div><div class="arrow">→</div>
  <div class="step a"><div class="t">Feature fusion</div><div class="d">256 + 256 → MLP</div></div><div class="arrow">→</div>
  <div class="step a"><div class="t">Softmax</div><div class="d">Authentic / Tampered scores</div></div>
</div>
<div class="dt-lane">Primary · DocTamper ResNet34 U-Net (document verdict + pixel localization)</div>
<div class="dt-flow">
  <div class="step b"><div class="t">Tile / resize</div><div class="d">512 windows · ImageNet norm (+ JPEG traces in V2)</div></div><div class="arrow">→</div>
  <div class="step b"><div class="t">U-Net</div><div class="d">raw logits</div></div><div class="arrow">→</div>
  <div class="step b"><div class="t">Sigmoid ×1</div><div class="d">probability map</div></div><div class="arrow">→</div>
  <div class="step b"><div class="t">Threshold</div><div class="d">binary mask · area ratio</div></div>
</div>
<div class="dt-flow" style="margin-top:8px">
  <div class="step b"><div class="t">256px tiles (V2)</div><div class="d">aligned to the JPEG grid</div></div><div class="arrow">→</div>
  <div class="step b"><div class="t">Patch head</div><div class="d">P(tile tampered)</div></div><div class="arrow">→</div>
  <div class="step b"><div class="t">Verdict</div><div class="d">Suspicious if any tile ≥ validation threshold</div></div>
</div>
<div class="dt-lane">Outputs</div>
<div class="dt-flow">
  <div class="step c"><div class="t">Mask · Heatmap · Overlay</div><div class="d">pixel-aligned, TURBO</div></div><div class="arrow">→</div>
  <div class="step c"><div class="t">Optional post-processing</div><div class="d">morphology · min-area (raw kept)</div></div><div class="arrow">→</div>
  <div class="step c"><div class="t">Reports</div><div class="d">PDF · PNG · JSON</div></div>
</div>
""",
        unsafe_allow_html=True,
    )


def footer() -> None:
    st.markdown(
        f'<div class="dt-footer">{settings.APP_NAME} v{settings.APP_VERSION} · academic research prototype · '
        "outputs are model scores, not legal evidence</div>",
        unsafe_allow_html=True,
    )


def no_result_notice() -> None:
    banner("No analysis yet. Upload a document on the Document Analysis page first.", "info", "ℹ️")
