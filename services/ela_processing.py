"""
Error Level Analysis -- exact copy of the training function
(doctamper-ai-casia-classification.ipynb, cell 26: `generate_ela_image`).

Do NOT change quality or enhancement: the CASIA checkpoint was trained with
JPEG quality 90 and brightness scaling to max-difference = 255.
"""
from __future__ import annotations

import io

from PIL import Image, ImageChops, ImageEnhance

from config.model_config import CASIA


def generate_ela_image(image: Image.Image, quality: int = CASIA.ela_quality) -> Image.Image:
    """Generate ELA from a PIL RGB image (full resolution, before resizing)."""
    if image.mode != "RGB":
        image = image.convert("RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    recompressed = Image.open(buffer).convert("RGB")

    ela = ImageChops.difference(image, recompressed)
    extrema = ela.getextrema()
    max_difference = max(channel[1] for channel in extrema)
    if max_difference > 0:
        ela = ImageEnhance.Brightness(ela).enhance(255.0 / max_difference)
    return ela


def ela_statistics(image: Image.Image, quality: int = CASIA.ela_quality) -> dict:
    """Raw (un-enhanced) ELA statistics, useful as a technical observation."""
    import numpy as np

    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    diff = np.asarray(ImageChops.difference(image.convert("RGB"), Image.open(buffer).convert("RGB")), dtype=np.float32)
    return {
        "raw_max_difference": int(diff.max()),
        "raw_mean_difference": round(float(diff.mean()), 3),
        "enhancement_scale": round(255.0 / diff.max(), 3) if diff.max() > 0 else None,
    }
