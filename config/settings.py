"""Application-wide settings. Override paths with environment variables."""
from __future__ import annotations

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

APP_NAME = "DocTamper AI"
APP_TAGLINE = "Intelligent Document Forgery Detection & Pixel-Level Tampering Localization"
APP_VERSION = "1.0.0"

# Checkpoints (configurable; see config/model_config.py for per-model settings)
CASIA_CHECKPOINT = os.environ.get(
    "CASIA_CHECKPOINT", str(ROOT_DIR / "models/checkpoints/casia_dual_stream_best.pth")
)
DOCTAMPER_CHECKPOINT = os.environ.get(
    "DOCTAMPER_CHECKPOINT", str(ROOT_DIR / "models/checkpoints/doctamper_v1_best.pth")
)
LOCALIZATION_THRESHOLD = float(os.environ.get("LOCALIZATION_THRESHOLD", "0.80"))

# Device: "auto" -> CUDA if available, else CPU
DEVICE_PREFERENCE = os.environ.get("DOCTAMPER_DEVICE", "auto")

# Upload limits
SUPPORTED_IMAGE_EXTENSIONS = ["png", "jpg", "jpeg", "webp", "tif", "tiff"]
SUPPORTED_EXTENSIONS = SUPPORTED_IMAGE_EXTENSIONS + ["pdf"]
MAX_UPLOAD_MB = 50
MAX_IMAGE_PIXELS = 60_000_000          # reject anything larger (decompression-bomb guard)
MAX_DISPLAY_SIDE = 2000                # images are downscaled to this for display / storage
PDF_RENDER_DPI = 150
MAX_PDF_PAGES = 50
TILED_MAX_SIDE = 4096                  # tiled mode downsizes beyond this

# Where optional evaluation artefacts (ROC data, threshold sweeps) are written
EVALUATION_RESULTS_DIR = ROOT_DIR / "evaluation" / "results"
METRICS_DIR = ROOT_DIR / "config" / "metrics"
REPORTS_DIR = ROOT_DIR / "reports"
ASSETS_DIR = ROOT_DIR / "assets"

# Theme
COLORS = {
    "bg": "#0A0F1E",
    "panel": "#111A2E",
    "panel_2": "#16213A",
    "border": "#22304F",
    "text": "#F3F6FC",
    "muted": "#9AA7C2",
    "blue": "#3B82F6",
    "cyan": "#22D3EE",
    "green": "#34D399",
    "amber": "#FBBF24",
    "red": "#F87171",
    "violet": "#A78BFA",
}

DOMAIN_WARNING = (
    "This input may be outside the validated document domain. "
    "Model predictions should not be interpreted as reliable forensic conclusions."
)

FORENSIC_DISCLAIMER = (
    "DocTamper AI is an academic research prototype. Its outputs are statistical model "
    "scores, not calibrated probabilities and not legal or forensic evidence. Results must "
    "be reviewed by a qualified examiner together with other evidence before any decision is made."
)
