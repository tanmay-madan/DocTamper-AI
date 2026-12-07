"""End-to-end pipeline, PDF / PNG / JSON exports, scenario coverage."""
import io
import json

import pymupdf as fitz
import numpy as np
import pytest
from PIL import Image

from services.pipeline import analyze
from services.postprocessing import PostProcessConfig
from services.preprocessing import load_input
from services.report_generator import full_resolution_png, generate_pdf_report, json_bytes

from .conftest import read


@pytest.fixture(scope="module")
def record(classifier, localizer):
    li = load_input(read("tampered_document.jpg"), "tampered_document.jpg")
    return analyze(li, classifier, localizer, declaration="scanned", mode="resize")


def test_pdf_report(record):
    pdf = generate_pdf_report(record, pp=PostProcessConfig(True, 3, 5, 0.01))
    assert pdf.startswith(b"%PDF")
    doc = fitz.open(stream=pdf, filetype="pdf")
    text = "".join(p.get_text() for p in doc)
    for needle in [record.report_id, "tampered_document.jpg", "CASIA", "DocTamper", "Altered Area Ratio",
                   "Model versions", "Limitations and disclaimer", "Technical observations"]:
        assert needle in text, needle
    assert doc.page_count >= 3


@pytest.mark.parametrize("kind", ["mask", "heatmap", "overlay", "mask_postprocessed"])
def test_png_exports_aligned(record, kind):
    png = full_resolution_png(record, kind, pp=PostProcessConfig(True, 3, 3, 0.0))
    img = Image.open(io.BytesIO(png))
    assert img.format == "PNG"
    assert img.size == record.work_image.size == (record.probability_map.shape[1], record.probability_map.shape[0])


def test_mask_png_matches_stats(record):
    m = np.asarray(Image.open(io.BytesIO(full_resolution_png(record, "mask"))))
    assert int((m > 0).sum()) == record.stats()["altered_pixels"]


def test_json_export(record):
    d = json.loads(json_bytes(record, threshold=0.6))
    assert d["report_id"] == record.report_id
    assert d["localization"]["threshold_used"] == 0.6
    assert d["localization"]["model_default_threshold"] == record.threshold   # 0.8 for V1, validation-chosen for V2
    assert set(d["classification"]["softmax_scores"]) == {"Authentic", "Tampered"}
    assert "not calibrated" in d["classification"]["note"]


def test_threshold_change_needs_no_inference(record):
    a, b = record.stats(0.5), record.stats(0.95)
    assert a["altered_pixels"] >= b["altered_pixels"]


@pytest.mark.parametrize("name,decl,in_domain", [
    ("authentic_document.jpg", "scanned", True),
    ("small_tamper_document.jpg", "scanned", True),
    ("ordinary_photo.jpg", "unknown", False),
    ("illustration.png", "unknown", False),
    ("two_page_document.pdf", "pdf", True),
])
def test_scenarios(classifier, localizer, name, decl, in_domain):
    li = load_input(read(name), name)
    rec = analyze(li, classifier, localizer, declaration=decl)
    assert (rec.validation.status == "in_domain") == in_domain
    if not in_domain:
        assert rec.verdict == "Unvalidated input"     # never a definitive class outside the domain
    assert rec.probability_map.shape == (rec.work_image.height, rec.work_image.width)


def test_large_image_scenario(classifier, localizer):
    li = load_input(read("large_document.jpg"), "large_document.jpg")
    rec = analyze(li, classifier, localizer, declaration="scanned", mode="resize")
    assert max(rec.work_image.size) <= 4096
    assert max(rec.display_image.size) <= 2000
    assert any("downscaled" in n for n in rec.input_notes)


def test_ground_truth_metrics_reported(classifier, localizer):
    """Synthetic GT: proves the metric path works. NOT an accuracy claim."""
    from services.metrics import segmentation_metrics
    li = load_input(read("tampered_document.jpg"), "tampered_document.jpg")
    rec = analyze(li, classifier, localizer, declaration="scanned", mode="tiled")
    gt = np.asarray(Image.open(read_path("tampered_document_gt.png")).convert("L")) > 0
    m = segmentation_metrics(rec.raw_mask().astype(bool), gt)
    assert 0 <= m["dice"] <= 1 and m["TP"] + m["FN"] == gt.sum()


def read_path(name):
    from .conftest import DATA
    return DATA / name
