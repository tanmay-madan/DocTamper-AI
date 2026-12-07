"""Mask / heatmap / overlay generation, alignment and post-processing."""
import numpy as np
from PIL import Image

from services.metrics import segmentation_metrics
from services.postprocessing import PostProcessConfig, component_count, connected_components, postprocess_mask
from services.visualization import (heatmap_rgb, mask_image, overlay_image, probability_histogram, resize_mask,
                                    resize_prob)


def test_mask_resize_is_nearest_and_binary():
    m = np.zeros((7, 9), np.uint8); m[2:5, 3:6] = 1
    r = resize_mask(m, (90, 70))
    assert set(np.unique(r)) <= {0, 1}
    assert r.shape == (70, 90)
    assert r[35, 45] == 1 and r[0, 0] == 0


def test_alignment_of_all_outputs():
    img = Image.new("RGB", (300, 200), "white")
    prob = np.zeros((200, 300), np.float32); prob[50:100, 100:200] = 1.0
    m = (prob >= 0.8).astype(np.uint8)
    heat = heatmap_rgb(prob)
    ov = np.asarray(overlay_image(img, prob, alpha=0.5, mask=m, outline=False))
    assert heat.shape[:2] == ov.shape[:2] == np.asarray(mask_image(m)).shape == (200, 300)
    # the flagged block differs from the unflagged background in the overlay at the same coordinates
    assert not np.array_equal(ov[75, 150], ov[10, 10])
    assert np.array_equal(np.asarray(mask_image(m))[75, 150], 255)


def test_heatmap_fixed_scale():
    a = heatmap_rgb(np.full((4, 4), 0.2, np.float32))
    b = heatmap_rgb(np.array([[0.2, 0.9]], np.float32))
    assert np.array_equal(a[0, 0], b[0, 0])     # same probability -> same colour, no per-image stretching


def test_prob_resize_preserves_range():
    p = np.random.default_rng(1).random((50, 60)).astype(np.float32)
    r = resize_prob(p, (600, 500))
    assert r.shape == (500, 600) and 0 <= r.min() and r.max() <= 1


def test_postprocessing_does_not_modify_raw():
    raw = np.zeros((100, 100), np.uint8); raw[10:40, 10:40] = 1; raw[80, 80] = 1
    before = raw.copy()
    out = postprocess_mask(raw, PostProcessConfig(True, 3, 0, 0.5))
    assert np.array_equal(raw, before)
    assert component_count(raw) == 2 and component_count(out) == 1


def test_postprocessing_disabled_is_identity():
    raw = (np.random.default_rng(0).random((50, 50)) > 0.7).astype(np.uint8)
    assert np.array_equal(postprocess_mask(raw, PostProcessConfig(False, 5, 5, 1.0)), raw)


def test_connected_components_ranked():
    m = np.zeros((50, 50), np.uint8); m[0:10, 0:10] = 1; m[30:32, 30:32] = 1
    regs = connected_components(m, np.full((50, 50), 0.9, np.float32))
    assert regs[0]["area_pixels"] == 100 and regs[1]["area_pixels"] == 4
    assert regs[0]["mean_probability"] == 0.9


def test_segmentation_metrics():
    t = np.zeros((10, 10), bool); t[:5] = True
    p = np.zeros((10, 10), bool); p[:5, :5] = True
    m = segmentation_metrics(p, t)
    assert m["TP"] == 25 and m["FN"] == 25 and m["FP"] == 0
    assert abs(m["dice"] - 2 / 3) < 1e-6 and abs(m["iou"] - 0.5) < 1e-6
    assert abs(m["pixel_precision"] - 1) < 1e-6 and abs(m["pixel_recall"] - 0.5) < 1e-6


def test_histogram_figure_builds():
    fig = probability_histogram(np.random.default_rng(0).random((300, 300)), 0.8)
    assert len(fig.data) == 1
