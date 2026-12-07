"""
JPEG recompression-error features for DocTamper V2 (shared verbatim by the V2 training notebook).

Why: document edits are mostly made by pasting/re-typing content into an already JPEG-compressed
page and saving again. Edited regions then respond differently to re-compression than untouched
regions (the same principle as ELA). Plain RGB hides this; these two channels expose it.

Definition (must stay identical between training and inference):
    for q in (75, 95):
        recompressed = JPEG_decode(JPEG_encode(rgb, quality=q))     # OpenCV, BGR order
        diff = mean_over_channels(|rgb - recompressed|)             # float32, HxW
        feature_q = log1p(diff) / log(256)                          # ~[0, 1]
The 8x8 JPEG grid matters: features are computed on the image (or crop) whose top-left corner
is aligned to the original grid. Crops/tiles therefore start at multiples of 8.
"""
from __future__ import annotations

import cv2
import numpy as np

JPEG_QUALITIES = (75, 95)
_LOG256 = float(np.log(256.0))


def compression_features(rgb: np.ndarray, qualities=JPEG_QUALITIES) -> np.ndarray:
    """uint8 HxWx3 RGB -> float32 HxWxK recompression-error maps in ~[0, 1]."""
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("compression_features expects a uint8 HxWx3 RGB array")
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    src = bgr.astype(np.int16)
    out = np.empty(rgb.shape[:2] + (len(qualities),), np.float32)
    for i, q in enumerate(qualities):
        ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(q)])
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        rec = cv2.imdecode(enc, cv2.IMREAD_COLOR).astype(np.int16)
        diff = np.abs(src - rec).mean(axis=2).astype(np.float32)
        out[..., i] = np.log1p(diff) / _LOG256
    return out


def build_input(rgb: np.ndarray, mean, std, with_compression: bool) -> np.ndarray:
    """uint8 RGB -> float32 CxHxW model input: ImageNet-normalised RGB (+ compression channels)."""
    x = rgb.astype(np.float32) / 255.0
    x = (x - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    if with_compression:
        x = np.concatenate([x, compression_features(rgb)], axis=2)
    return np.ascontiguousarray(x.transpose(2, 0, 1))
