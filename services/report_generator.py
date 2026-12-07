"""Forensic PDF report (ReportLab) + PNG / JSON export bundles."""
from __future__ import annotations

import io
import json

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (Image as RLImage, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

from config import settings
from services.pipeline import AnalysisRecord
from services.postprocessing import PostProcessConfig, component_count
from services.visualization import (heatmap_image, mask_image, overlay_image, resize_mask, resize_prob,
                                    verdict_tiles_image)

NAVY = colors.HexColor("#0A0F1E")
PANEL = colors.HexColor("#16213A")
BLUE = colors.HexColor("#3B82F6")
CYAN = colors.HexColor("#22D3EE")
GREY = colors.HexColor("#5B6785")
LIGHT = colors.HexColor("#EEF2FA")
RED = colors.HexColor("#DC2626")
GREEN = colors.HexColor("#059669")
AMBER = colors.HexColor("#B45309")


def render_outputs(rec: AnalysisRecord, threshold: float | None = None, alpha: float = 0.45,
                   colormap: str = "TURBO", pp: PostProcessConfig | None = None) -> dict[str, Image.Image]:
    """Aligned visual outputs at display resolution (masks resized with NEAREST)."""
    t = rec.threshold if threshold is None else threshold
    size = rec.display_image.size
    prob_d = resize_prob(rec.prob, size)
    raw = rec.raw_mask(t)
    mask_d = resize_mask(raw, size)
    out = {
        "original": rec.display_image,
        "mask": mask_image(mask_d),
        "heatmap": heatmap_image(prob_d, colormap),
        "overlay": overlay_image(rec.display_image, prob_d, alpha, colormap, mask=mask_d),
    }
    if pp is not None and pp.enabled:
        post = rec.processed_mask(t, pp)
        out["mask_postprocessed"] = mask_image(resize_mask(post, size))
    if rec.patch_verdict is not None:
        pv = rec.patch_verdict
        out["verdict_tiles"] = verdict_tiles_image(rec.display_image, pv.tile_probs, pv.tile_size,
                                                   rec.work_image.size, pv.threshold)
    return out


def _rl_image(img: Image.Image, max_w: float, max_h: float) -> RLImage:
    buf = io.BytesIO()
    im = img.copy()
    im.thumbnail((1400, 1400), Image.NEAREST if im.mode == "L" else Image.LANCZOS)
    if im.mode == "L":
        im.save(buf, "PNG")                      # binary masks stay lossless
    else:
        im.convert("RGB").save(buf, "JPEG", quality=88)  # keeps the PDF small
    buf.seek(0)
    ratio = min(max_w / im.width, max_h / im.height)
    return RLImage(buf, width=im.width * ratio, height=im.height * ratio)


def _table(rows, col_widths, header=True):
    t = Table(rows, colWidths=col_widths, hAlign="LEFT")
    style = [
        ("FONT", (0, 0), (-1, -1), "Helvetica", 8.5),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#1F2937")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#CBD5E1")),
        ("ROWBACKGROUNDS", (0, 1 if header else 0), (-1, -1), [colors.white, LIGHT]),
        ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), PANEL), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                  ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8.5)]
    else:
        style += [("FONT", (0, 0), (0, -1), "Helvetica-Bold", 8.5)]
    t.setStyle(TableStyle(style))
    return t


def generate_pdf_report(rec: AnalysisRecord, threshold: float | None = None, alpha: float = 0.45,
                        colormap: str = "TURBO", pp: PostProcessConfig | None = None) -> bytes:
    t = rec.threshold if threshold is None else threshold
    imgs = render_outputs(rec, t, alpha, colormap, pp)
    stats = rec.stats(t)
    c = rec.classification
    v = rec.validation
    info = rec.input_info

    styles = getSampleStyleSheet()
    H1 = ParagraphStyle("H1", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=15,
                        textColor=NAVY, spaceBefore=8, spaceAfter=6)
    H2 = ParagraphStyle("H2", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=11.5,
                        textColor=BLUE, spaceBefore=10, spaceAfter=4)
    B = ParagraphStyle("B", parent=styles["BodyText"], fontName="Helvetica", fontSize=9, leading=12.5,
                       alignment=TA_LEFT)
    SM = ParagraphStyle("SM", parent=B, fontSize=7.8, leading=10.5, textColor=GREY)
    WARN = ParagraphStyle("WARN", parent=B, textColor=AMBER, fontName="Helvetica-Bold")

    buf = io.BytesIO()
    W = A4[0] - 30 * mm

    def header_footer(canvas, doc):
        canvas.saveState()
        canvas.setFillColor(NAVY)
        canvas.rect(0, A4[1] - 22 * mm, A4[0], 22 * mm, fill=1, stroke=0)
        logo = settings.ASSETS_DIR / "logo.png"
        if logo.exists():
            canvas.drawImage(str(logo), 15 * mm, A4[1] - 18.5 * mm, 14 * mm, 14 * mm, mask="auto")
        canvas.setFillColor(colors.white)
        canvas.setFont("Helvetica-Bold", 14)
        canvas.drawString(32 * mm, A4[1] - 11 * mm, settings.APP_NAME + "  |  Forensic Analysis Report")
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(CYAN)
        canvas.drawString(32 * mm, A4[1] - 16 * mm, settings.APP_TAGLINE)
        canvas.setFillColor(GREY)
        canvas.setFont("Helvetica", 7.5)
        canvas.drawString(15 * mm, 10 * mm, f"Report {rec.report_id}  -  research prototype, not legal evidence")
        canvas.drawRightString(A4[0] - 15 * mm, 10 * mm, f"Page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm,
                            topMargin=28 * mm, bottomMargin=18 * mm,
                            title=f"DocTamper AI report {rec.report_id}", author=settings.APP_NAME)
    story = []

    story.append(Paragraph("Analysis summary", H1))
    story.append(_table([
        ["Report ID", rec.report_id],
        ["Analysis date/time (UTC)", rec.timestamp.strftime("%Y-%m-%d %H:%M:%S")],
        ["Uploaded file", info["filename"]],
        ["Format / size", f"{info['format']} ({info['compression']}), {info['width']}x{info['height']} px, {info['size_kb']} KB"],
        ["Document screening", f"{v.label}  (declared: {v.to_dict()['user_declaration']})"],
        ["Headline", rec.verdict],
        ["Total inference time", f"{rec.timings_ms['total']:.0f} ms ({rec.model_info['doctamper']['device']})"],
    ], [50 * mm, W - 50 * mm], header=False))
    if v.status != "in_domain":
        story += [Spacer(1, 4), Paragraph("Warning: " + settings.DOMAIN_WARNING, WARN)]

    ver = rec.model_info["doctamper"]["version"].upper()
    story.append(Paragraph(f"1. Document verdict (DocTamper {ver})", H2))
    pv = rec.patch_verdict
    if pv is not None:
        story.append(_table([
            ["Verdict", "Highest tile score", "Threshold (validation)", "Tiles flagged", "Tile size", "Time"],
            [pv.label + ("" if v.status == "in_domain" else " (unvalidated input)"), f"{pv.score:.4f}",
             f"{pv.threshold:.4f}", f"{pv.flagged} / {pv.tile_probs.size}", f"{pv.tile_size}px", f"{pv.inference_ms:.0f} ms"],
        ], [W * .26, W * .16, W * .18, W * .14, W * .12, W * .14]))
        story.append(Spacer(1, 3))
        story.append(Paragraph(
            "A patch classification head scores each JPEG-grid-aligned tile; the document is Suspicious if any tile "
            "reaches the threshold chosen on validation data. Scores are model outputs, not guarantees.", SM))
    else:
        story.append(Paragraph("No calibrated verdict: DocTamper V1 has no verdict head. Use the localization "
                               "evidence below.", B))

    story.append(Paragraph(f"2. DocTamper {ver} pixel-level localization", H2))
    story.append(_table([
        ["Mode", "Threshold", "Altered pixels", "Total pixels", "Altered area", "Min / Mean / Max prob."],
        [rec.localization_mode, f"{t:.2f}" + (" (default)" if abs(t - rec.threshold) < 1e-9 else f" (default {rec.threshold:.2f})"),
         f"{stats['altered_pixels']:,}", f"{stats['total_pixels']:,}", f"{stats['altered_area_percent']:.3f}%",
         f"{stats['min_probability']:.3f} / {stats['mean_probability']:.3f} / {stats['max_probability']:.3f}"],
    ], [W * .1, W * .17, W * .16, W * .16, W * .14, W * .27]))
    story.append(Spacer(1, 3))
    story.append(Paragraph(
        f"Altered Area Ratio = positive mask pixels / total pixels x 100, computed on the raw thresholded "
        f"mask at {rec.work_image.width}x{rec.work_image.height}. Raw mask components: "
        f"{component_count(rec.raw_mask(t))}.", SM))

    story.append(Paragraph("3. Supplementary: CASIA image-level score", H2))
    story.append(_table([
        ["Predicted class", "Authentic score", "Tampered score", "Score margin", "Time"],
        [c.predicted_class, f"{c.scores['Authentic']:.4f}", f"{c.scores['Tampered']:.4f}", f"{c.margin:.4f}",
         f"{c.inference_ms:.0f} ms"],
    ], [W * .24, W * .19, W * .19, W * .19, W * .19]))
    story.append(Spacer(1, 3))
    story.append(Paragraph(
        "Scores are softmax outputs of the Dual-Stream CNN (RGB + ELA, JPEG quality 90, 224x224). They are "
        "not calibrated probabilities. The model was trained on CASIA v1/v2 natural photographs, not documents, "
        "so document inputs are outside its validated domain.", SM))

    cell_w, cell_h = (W - 6 * mm) / 2, 92 * mm
    grid = [
        [_rl_image(imgs["original"], cell_w, cell_h), _rl_image(imgs["mask"], cell_w, cell_h)],
        [Paragraph("<b>Original document</b>", SM), Paragraph(f"<b>Predicted binary mask</b> (raw, threshold {t:.2f})", SM)],
        [_rl_image(imgs["heatmap"], cell_w, cell_h), _rl_image(imgs["overlay"], cell_w, cell_h)],
        [Paragraph(f"<b>Probability heatmap</b> ({colormap}, fixed 0-1 scale)", SM),
         Paragraph(f"<b>Heatmap overlay</b> (opacity {alpha:.2f}, white = mask outline)", SM)],
    ]
    g = Table(grid, colWidths=[cell_w + 3 * mm] * 2)
    g.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    story += [PageBreak(), Paragraph("Visual outputs", H1), g]
    if "verdict_tiles" in imgs:
        story.append(KeepTogether([Paragraph("Document verdict tiles", H2),
                                   Paragraph("Red tiles reached the verdict threshold.", SM),
                                   _rl_image(imgs["verdict_tiles"], W * .55, 95 * mm)]))

    if pp is not None and pp.enabled and "mask_postprocessed" in imgs:
        post = rec.processed_mask(t, pp)
        story.append(KeepTogether([
            Paragraph("Optional post-processed mask", H2),
            Paragraph(f"Opening {pp.opening_kernel}px, closing {pp.closing_kernel}px, minimum component "
                      f"{pp.min_component_area_percent}% of image. Area {100 * post.sum() / post.size:.3f}% "
                      f"({component_count(post)} components). The raw mask above is the model prediction.", SM),
            _rl_image(imgs["mask_postprocessed"], W * .5, 80 * mm),
        ]))

    story += [PageBreak(), Paragraph("Technical observations", H1)]
    for o in rec.observations:
        story.append(Paragraph("&bull; " + o, B))
    story.append(Paragraph("Document screening details", H2))
    story.append(Paragraph("Method: " + v.to_dict()["method"] + ".", SM))
    for r in v.reasons:
        story.append(Paragraph("&bull; " + r, B))

    m = rec.model_info
    story.append(Paragraph("Model versions", H2))
    story.append(_table([
        ["Component", "Architecture", "Checkpoint", "SHA-256 (prefix)", "Epoch", "Input"],
        ["CASIA " + m["casia"]["version"], m["casia"]["architecture"], m["casia"]["checkpoint"],
         m["casia"]["checkpoint_sha256"], str(m["casia"]["checkpoint_epoch"]), m["casia"]["input_size"]],
        ["DocTamper " + m["doctamper"]["version"], m["doctamper"]["architecture"], m["doctamper"]["checkpoint"],
         m["doctamper"]["checkpoint_sha256"], str(m["doctamper"]["checkpoint_epoch"]), m["doctamper"]["input_size"]],
    ], [W * .15, W * .17, W * .25, W * .19, W * .08, W * .16]))
    story.append(Paragraph("Inference time", H2))
    story.append(_table([["Stage", "ms"]] + [[k.title(), f"{v_:.1f}"] for k, v_ in rec.timings_ms.items()],
                        [W * .4, W * .2]))

    story.append(Paragraph("Limitations and disclaimer", H2))
    for txt in [
        settings.FORENSIC_DISCLAIMER,
        "CASIA classifier (supplementary): trained and tested on natural photographs (CASIA v1/v2). In its training "
        "data all TIFF images were Tampered, a format confound. It has not been validated on documents.",
        ("DocTamper V1 localization: pilot model (5,000 training samples, 8 epochs). Held-out test Dice and IoU are "
         "modest and pixel precision is low, so false-positive regions are expected." if ver == "V1" else
         "DocTamper V2: trained and evaluated on DocTamper; performance on other document sources, phone photos or "
         "AI-generated edits may be lower. The verdict threshold is calibrated per 256px tile, so the page-level "
         "false-alarm rate is higher than the per-tile rate."),
        "Document screening uses interpretable heuristics and the user's declaration; it is not a trained or "
        "validated document classifier.",
        "Nothing in this report should be treated as definitive or as legal evidence.",
    ]:
        story.append(Paragraph("&bull; " + txt, B))

    doc.build(story, onFirstPage=header_footer, onLaterPages=header_footer)
    return buf.getvalue()


def json_bytes(rec: AnalysisRecord, threshold: float | None = None, pp: PostProcessConfig | None = None) -> bytes:
    return json.dumps(rec.to_json_dict(threshold, pp), indent=2, default=str).encode("utf-8")


def full_resolution_png(rec: AnalysisRecord, kind: str, threshold: float | None = None, alpha: float = 0.45,
                        colormap: str = "TURBO", pp: PostProcessConfig | None = None) -> bytes:
    """PNG exports at analysis resolution (aligned 1:1 with the probability map)."""
    t = rec.threshold if threshold is None else threshold
    prob = rec.prob
    if kind == "mask":
        img = mask_image(rec.raw_mask(t))
    elif kind == "mask_postprocessed":
        img = mask_image(rec.processed_mask(t, pp or PostProcessConfig(enabled=False)))
    elif kind == "heatmap":
        img = heatmap_image(prob, colormap)
    elif kind == "overlay":
        img = overlay_image(rec.work_image, prob, alpha, colormap, mask=rec.raw_mask(t))
    else:
        raise ValueError(kind)
    buf = io.BytesIO()
    img.save(buf, "PNG", optimize=False)
    return buf.getvalue()
