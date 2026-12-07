"""Optional mask post-processing. Never overwrites the raw model mask."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass
class PostProcessConfig:
    enabled: bool = False
    opening_kernel: int = 0        # removes thin/isolated speckles (0 = off)
    closing_kernel: int = 0        # fills small gaps inside regions (0 = off)
    min_component_area_percent: float = 0.0   # drop components smaller than this % of the image

    def to_dict(self) -> dict:
        return asdict(self)


def _odd(k: int) -> int:
    return k if k % 2 else k + 1


def postprocess_mask(mask: np.ndarray, cfg: PostProcessConfig) -> np.ndarray:
    out = (mask > 0).astype(np.uint8)
    if not cfg.enabled:
        return out
    if cfg.opening_kernel > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd(cfg.opening_kernel),) * 2)
        out = cv2.morphologyEx(out, cv2.MORPH_OPEN, k)
    if cfg.closing_kernel > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd(cfg.closing_kernel),) * 2)
        out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, k)
    if cfg.min_component_area_percent > 0:
        min_area = cfg.min_component_area_percent / 100.0 * out.size
        n, labels, stats, _ = cv2.connectedComponentsWithStats(out, connectivity=8)
        keep = np.zeros(n, bool)
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
        out = keep[labels].astype(np.uint8)
    return out


def connected_components(mask: np.ndarray, prob: np.ndarray | None = None, top: int = 20) -> list[dict]:
    """Region list sorted by area (largest first)."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    total = mask.size
    order = (np.argsort(-stats[1:, cv2.CC_STAT_AREA]) + 1) if n > 1 else np.array([], int)
    if top:
        order = order[:top]
    means = None
    if prob is not None and n > 1:
        sums = np.bincount(labels.ravel(), weights=prob.ravel().astype(np.float64), minlength=n)
        means = sums / np.maximum(stats[:, cv2.CC_STAT_AREA], 1)
    regions = []
    for rank, i in enumerate(order, 1):
        x, y, w, h, area = stats[i]
        r = {
            "rank": rank, "x": int(x), "y": int(y), "width": int(w), "height": int(h),
            "area_pixels": int(area), "area_percent": round(100 * area / total, 4),
        }
        if means is not None:
            r["mean_probability"] = round(float(means[i]), 4)
            r["max_probability"] = round(float(prob[y:y + h, x:x + w][labels[y:y + h, x:x + w] == i].max()), 4)
        regions.append(r)
    return regions


def component_count(mask: np.ndarray) -> int:
    n, _ = cv2.connectedComponents((mask > 0).astype(np.uint8), connectivity=8)
    return n - 1
