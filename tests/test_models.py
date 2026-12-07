"""Checkpoint loading, architecture compatibility, inference shapes and value ranges."""
import numpy as np
import pytest
import torch
from PIL import Image

from config.model_config import CASIA, get_doctamper_config
from models.casia_model import DualStreamCNN
from models.checkpoint_utils import CheckpointError, load_checkpoint, strict_load
from models.doctamper_model import ResNet34UNet, build_doctamper_model
from services.localization import probability_statistics


# ---------------- CASIA ----------------
def test_casia_checkpoint_strict_load():
    ck = load_checkpoint(CASIA.checkpoint)
    assert ck["meta"]["epoch"] == 13
    assert len(ck["state_dict"]) == 67
    rep = strict_load(DualStreamCNN(), ck["state_dict"], "casia")
    assert rep["strict"] and rep["parameters"] == 943_746


def test_casia_forward_shape():
    m = DualStreamCNN().eval()
    with torch.inference_mode():
        out = m(torch.rand(2, 3, 224, 224), torch.rand(2, 3, 224, 224))
    assert out.shape == (2, 2)


def test_casia_preprocessing_matches_training(classifier):
    img = Image.new("RGB", (640, 480), (200, 180, 160))
    rgb, ela, ela_img = classifier.preprocess(img)
    assert rgb.shape == ela.shape == (1, 3, 224, 224)
    assert 0.0 <= rgb.min() and rgb.max() <= 1.0      # ToTensor only, no mean/std normalisation
    assert ela_img.size == img.size                   # ELA computed BEFORE resizing


def test_casia_prediction_and_class_mapping(classifier, samples):
    r = classifier.predict(Image.open(samples / "authentic_document.jpg").convert("RGB"))
    assert set(r.scores) == {"Authentic", "Tampered"}
    assert abs(sum(r.scores.values()) - 1.0) < 1e-5  # softmax
    assert r.predicted_class == CASIA.class_names[int(np.argmax(r.logits))]
    assert CASIA.class_names == ("Authentic", "Tampered")


def test_casia_softmax_consistent_with_logits(classifier, samples):
    r = classifier.predict(Image.open(samples / "ordinary_photo.jpg").convert("RGB"))
    expected = torch.softmax(torch.tensor(r.logits), 0).numpy()
    assert np.allclose(expected, [r.scores["Authentic"], r.scores["Tampered"]], atol=1e-6)


def test_casia_deterministic(classifier, samples):
    img = Image.open(samples / "tampered_document.jpg").convert("RGB")
    assert classifier.predict(img).logits == classifier.predict(img).logits


# ---------------- DocTamper ----------------
def test_doctamper_checkpoint_strict_load():
    cfg = get_doctamper_config("v1")
    ck = load_checkpoint(cfg.checkpoint)
    assert ck["meta"]["image_size"] == 512 and ck["meta"]["architecture"] == "ResNet34UNet"
    rep = strict_load(build_doctamper_model(cfg.architecture), ck["state_dict"], "doctamper")
    assert rep["tensors"] == 272 and rep["parameters"] == 24_512_417


def test_doctamper_threshold_from_metadata():
    import json
    from config import settings
    cfg = get_doctamper_config("v1")
    meta = json.loads((settings.METRICS_DIR / cfg.metrics_file).read_text())
    assert cfg.threshold == meta["best_validation_threshold"] == 0.8


def test_unet_returns_logits_not_probabilities():
    m = ResNet34UNet().eval()
    with torch.inference_mode():
        out = m(torch.randn(1, 3, 256, 256) * 3)
    assert out.shape == (1, 1, 256, 256)


@pytest.mark.parametrize("mode", ["resize", "tiled"])
def test_localization_probability_map(localizer, samples, mode):
    img = Image.open(samples / "tampered_document.jpg").convert("RGB")
    r = localizer.predict(img, mode=mode)
    p = r.probability_map
    assert p.shape == (img.height, img.width)          # aligned with the input image
    assert p.dtype == np.float32
    assert 0.0 <= p.min() and p.max() <= 1.0
    # sigmoid applied exactly once: a double sigmoid would squeeze values into [0.5, 0.731]
    assert p.min() < 0.5 and p.max() > 0.731


def test_resize_preprocessing_normalisation(localizer):
    x = localizer.preprocess_resize(Image.new("RGB", (100, 300), (124, 116, 104)))
    channels = 5 if localizer.config.input_compression else 3     # V2 adds 2 JPEG-trace channels
    assert x.shape == (1, channels, 512, 512)
    assert torch.allclose(x[:, :3].mean(), torch.tensor(0.0), atol=0.02)  # ImageNet mean colour -> ~0


def test_thresholding_and_altered_area():
    prob = np.zeros((100, 200), np.float32)
    prob[:10, :50] = 0.9
    prob[10:20, :50] = 0.8          # exactly at threshold counts as positive (>=)
    prob[20:30, :50] = 0.79
    s = probability_statistics(prob, 0.8)
    assert s["altered_pixels"] == 1000 and s["total_pixels"] == 20000
    assert s["altered_area_percent"] == pytest.approx(5.0)
    assert s["max_probability"] == pytest.approx(0.9) and s["min_probability"] == 0.0


def test_missing_checkpoint_raises(tmp_path):
    with pytest.raises(CheckpointError):
        load_checkpoint(tmp_path / "nope.pth")


def test_wrong_architecture_rejected():
    ck = load_checkpoint(CASIA.checkpoint)
    with pytest.raises(CheckpointError):
        strict_load(ResNet34UNet(), ck["state_dict"], "mismatch")
