"""
DocTamper V2 code paths (model, compression features, patch verdict, pipeline, report).

No trained V2 checkpoint is bundled, so these tests build a V2 checkpoint initialised from V1
(random verdict head) in a temp folder. They check plumbing and alignment, not accuracy.
"""
import dataclasses

import numpy as np
import pytest
import torch
from PIL import Image

from config.model_config import get_doctamper_config
from models.checkpoint_utils import load_checkpoint
from models.doctamper_model import ResNet34UNet, ResNet34UNetV2, split_outputs
from services.compression_features import build_input, compression_features
from services.localization import DocTamperLocalizer

from .conftest import read


@pytest.fixture(scope="module")
def v2_localizer(tmp_path_factory):
    v1 = load_checkpoint(get_doctamper_config("v1").checkpoint)["state_dict"]
    m = ResNet34UNetV2()
    m.init_from_v1(v1)
    path = tmp_path_factory.mktemp("v2") / "doctamper_v2_best.pth"
    torch.save({"model_state_dict": m.state_dict(), "architecture": "ResNet34UNetV2", "steps": 1,
                "cls_threshold": 0.5, "threshold": 0.6}, path)
    cfg = dataclasses.replace(get_doctamper_config("v2"), checkpoint=str(path), threshold=0.6, cls_threshold=0.5)
    return DocTamperLocalizer(cfg)


def test_v2_init_from_v1_preserves_rgb_behaviour():
    """With zero-initialised extra channels, V2's segmentation equals V1's on the same RGB input."""
    v1_sd = load_checkpoint(get_doctamper_config("v1").checkpoint)["state_dict"]
    v1 = ResNet34UNet(); v1.load_state_dict(v1_sd); v1.eval()
    v2 = ResNet34UNetV2(); rep = v2.init_from_v1(v1_sd); v2.eval()
    assert rep["loaded"] == 272 and not rep["skipped"]
    x = torch.randn(1, 3, 128, 128)
    with torch.inference_mode():
        a = v1(x)
        b, logit = v2(torch.cat([x, torch.rand(1, 2, 128, 128)], 1))
    assert torch.allclose(a, b, atol=1e-5) and logit.shape == (1,)


def test_split_outputs():
    t = torch.zeros(1, 1, 4, 4)
    assert split_outputs(t)[1] is None
    assert split_outputs((t, torch.zeros(1)))[1].shape == (1,)


def test_compression_features_properties():
    rgb = np.asarray(Image.open(read_path("tampered_document.jpg")).convert("RGB"))[:256, :256]
    f = compression_features(np.ascontiguousarray(rgb))
    assert f.shape == (256, 256, 2) and f.dtype == np.float32
    assert 0 <= f.min() and f.max() <= 1
    assert f[..., 0].mean() > f[..., 1].mean()          # q=75 re-compression differs more than q=95
    flat = np.full((64, 64, 3), 200, np.uint8)
    assert compression_features(flat).max() < 0.05
    x = build_input(np.ascontiguousarray(rgb), (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), True)
    assert x.shape == (5, 256, 256)


def test_v2_localization_and_verdict(v2_localizer):
    img = Image.open(read_path("tampered_document.jpg")).convert("RGB")
    r = v2_localizer.predict(img, mode="tiled")
    assert r.probability_map.shape == (img.height, img.width)
    pv = v2_localizer.patch_verdict(img)
    assert pv.tile_probs.shape == (int(np.ceil(img.height / 256)), int(np.ceil(img.width / 256)))
    assert 0 <= pv.score <= 1 and pv.threshold == 0.5
    assert pv.label in ("Suspicious", "No evidence of tampering")
    assert pv.suspicious == (pv.tile_probs.max() >= 0.5)
    assert v2_localizer.info()["input_channels"] == 5


def test_v2_pipeline_report(classifier, v2_localizer):
    import json

    from services.pipeline import analyze
    from services.preprocessing import load_input
    from services.report_generator import generate_pdf_report, json_bytes

    rec = analyze(load_input(read("tampered_document.jpg"), "tampered_document.jpg"), classifier, v2_localizer,
                  declaration="scanned", mode="tiled")
    assert rec.verdict == rec.patch_verdict.label
    d = json.loads(json_bytes(rec))
    assert d["document_verdict"]["label"] == rec.verdict and "supplementary" in d["classification"]["role"]
    assert generate_pdf_report(rec).startswith(b"%PDF")
    rec2 = analyze(load_input(read("illustration.png"), "illustration.png"), classifier, v2_localizer,
                   declaration="unknown", mode="tiled")
    assert rec2.verdict == "Unvalidated input"


def test_v1_has_no_verdict():
    v1 = DocTamperLocalizer(get_doctamper_config("v1"))
    assert v1.patch_verdict(Image.new("RGB", (300, 300), "white")) is None


def read_path(name):
    from .conftest import DATA
    return DATA / name


# ---- born-digital caution (no model needed: the rule only reads three fields) ----
from types import SimpleNamespace

from services.pipeline import AnalysisRecord


def _stub(compression, suspicious, channels=5, verdict=True):
    pv = SimpleNamespace(suspicious=suspicious) if verdict else None
    return SimpleNamespace(patch_verdict=pv, input_info={"compression": compression},
                           model_info={"doctamper": {"input_channels": channels}})


def test_caution_for_suspicious_non_jpeg_v2():
    assert AnalysisRecord.caution.fget(_stub("rendered (lossless raster)", True))
    assert AnalysisRecord.caution.fget(_stub("lossless", True))


def test_no_caution_for_jpeg_clean_or_v1():
    assert AnalysisRecord.caution.fget(_stub("lossy (JPEG)", True)) is None
    assert AnalysisRecord.caution.fget(_stub("lossless", False)) is None
    assert AnalysisRecord.caution.fget(_stub("lossless", True, channels=3)) is None
    assert AnalysisRecord.caution.fget(_stub("lossless", True, verdict=False)) is None
