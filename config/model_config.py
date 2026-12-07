"""
Model configuration -- the single place to change when swapping DocTamper V1 -> V2.

Every value below was taken from the training notebooks and recovery metadata:
  CASIA     : doctamper-ai-casia-classification.ipynb (cells 26, 27, 30, 33, 34)
              + DocTamperAI_Recovery-CASIA.zip/metadata.json
  DocTamper : DocTamperAI_Clean_Segmentation.ipynb (sections 5, 7, 9, 10, 12)
              + DocTamperAI_Segmentation_Recovery.zip/metrics_and_config.json

To deploy DocTamper V2:
  1. Put the checkpoint in models/checkpoints/ (e.g. doctamper_v2_best.pth).
  2. If the architecture changed, register it in models/doctamper_model.py::ARCHITECTURES.
  3. Add a "v2" entry to DOCTAMPER_VERSIONS (threshold chosen on VALIDATION data only).
  4. Add config/metrics/doctamper_v2_metrics.json (+ training history CSV if available).
  5. Set ACTIVE_DOCTAMPER_VERSION = "v2" (or env DOCTAMPER_VERSION=v2).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from config import settings


@dataclass(frozen=True)
class CasiaConfig:
    name: str = "CASIA Dual-Stream CNN"
    version: str = "v1"
    architecture: str = "DualStreamCNN"
    checkpoint: str = settings.CASIA_CHECKPOINT
    image_size: int = 224                       # transforms.Resize((224, 224))
    # Training used transforms.ToTensor() only -> values in [0, 1], NO mean/std normalisation.
    normalize_mean: tuple | None = None
    normalize_std: tuple | None = None
    resize_interpolation: str = "bilinear"      # torchvision Resize default on PIL images
    ela_quality: int = 90                       # ELA_QUALITY = 90
    ela_format: str = "JPEG"
    ela_enhance: str = "brightness_scale_to_255"  # ImageEnhance.Brightness(255/max_diff)
    ela_before_resize: bool = True              # ELA generated on full-res image, then resized
    class_names: tuple = ("Authentic", "Tampered")  # label_id 0 / 1
    training_dataset: str = "CASIA v1.0 + v2.0 (natural-image splicing / copy-move)"
    metrics_file: str = "casia_v1_metadata.json"


@dataclass(frozen=True)
class DocTamperConfig:
    name: str
    version: str
    architecture: str
    checkpoint: str
    image_size: int
    normalize_mean: tuple
    normalize_std: tuple
    threshold: float
    threshold_source: str
    metrics_file: str
    history_file: str | None
    notes: list = field(default_factory=list)
    input_compression: bool = False          # V2: +2 JPEG recompression channels
    has_patch_head: bool = False              # V2: patch-level "tampered?" classifier
    patch_size: int = 256                     # verdict tile size (V2)
    cls_threshold: float | None = None        # verdict threshold (validation, Youden J)
    verdict_file: str | None = None
    default_mode: str = "resize"


def _json(name: str) -> dict:
    import json
    try:
        return json.loads((settings.METRICS_DIR / name).read_text())
    except (FileNotFoundError, ValueError):
        return {}


def _v2_config() -> DocTamperConfig:
    """V2 values are read from the files exported by kaggle/DocTamperAI_V2_Training.ipynb."""
    m, v = _json("doctamper_v2_metrics.json"), _json("doctamper_v2_verdict.json")
    return DocTamperConfig(
        name="DocTamper ResNet34 U-Net V2",
        version="v2",
        architecture="ResNet34UNetV2",
        checkpoint=os.environ.get("DOCTAMPER_V2_CHECKPOINT",
                                  str(settings.ROOT_DIR / "models/checkpoints/doctamper_v2_best.pth")),
        image_size=512,
        normalize_mean=(0.485, 0.456, 0.406),
        normalize_std=(0.229, 0.224, 0.225),
        threshold=float(m.get("best_validation_threshold", 0.5)),
        threshold_source=f"Max mean Dice on {m.get('validation_samples', '?')} validation images, grid 0.05-0.95",
        metrics_file="doctamper_v2_metrics.json",
        history_file="doctamper_v2_training_history.csv",
        notes=[
            f"Fine-tuned from {m.get('initialised_from', 'V1')} for {m.get('training_minutes', '?')} min "
            f"({m.get('patches_seen', 0):,} patches of {m.get('crop_size', 256)}px) on the full training pool.",
            "Inputs: RGB + JPEG recompression error (q=75, 95). Patch verdict head trained on clean vs tampered tiles.",
        ],
        input_compression=True,
        has_patch_head=True,
        patch_size=int(v.get("tile_size", 256)),
        cls_threshold=float(v["cls_threshold"]) if "cls_threshold" in v else None,
        verdict_file="doctamper_v2_verdict.json",
        default_mode="tiled",
    )


DOCTAMPER_VERSIONS: dict[str, DocTamperConfig] = {
    "v1": DocTamperConfig(
        name="DocTamper ResNet34 U-Net",
        version="v1",
        architecture="ResNet34UNet",
        checkpoint=settings.DOCTAMPER_CHECKPOINT,
        image_size=512,
        normalize_mean=(0.485, 0.456, 0.406),   # ImageNet
        normalize_std=(0.229, 0.224, 0.225),
        threshold=settings.LOCALIZATION_THRESHOLD,  # 0.80
        threshold_source="Selected on validation split (500 samples), grid 0.10-0.80 step 0.05",
        metrics_file="doctamper_v1_metrics.json",
        history_file="doctamper_v1_training_history.csv",
        notes=[
            "Pilot run: 5,000 training / 500 validation samples, 8 epochs.",
            "Selected threshold 0.80 is the upper edge of the searched grid; "
            "the true validation optimum may lie above 0.80.",
        ],
    ),
    "v2": _v2_config(),
}


def v2_installed() -> bool:
    return Path(DOCTAMPER_VERSIONS["v2"].checkpoint).is_file() and bool(_json("doctamper_v2_metrics.json"))


# V2 is used automatically once its recovery ZIP has been installed (tools/setup_checkpoints.py).
ACTIVE_DOCTAMPER_VERSION = os.environ.get("DOCTAMPER_VERSION") or ("v2" if v2_installed() else "v1")

CASIA = CasiaConfig()


def available_versions() -> list[str]:
    return ["v1"] + (["v2"] if v2_installed() else [])


def get_doctamper_config(version: str | None = None) -> DocTamperConfig:
    version = version or ACTIVE_DOCTAMPER_VERSION
    if version not in DOCTAMPER_VERSIONS:
        raise KeyError(f"DocTamper version '{version}' not configured. Available: {list(DOCTAMPER_VERSIONS)}")
    return DOCTAMPER_VERSIONS[version]
