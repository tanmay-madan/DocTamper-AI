"""Verified model metrics (read from recovery files) and segmentation metric functions."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import settings
from config.model_config import CASIA, get_doctamper_config


# ---------------- segmentation metrics (for ground-truth comparisons) ----------------
def segmentation_metrics(pred: np.ndarray, truth: np.ndarray, eps: float = 1e-7) -> dict:
    """Same definitions as the training notebook (Dice/IoU with eps; pixel precision/recall)."""
    p, t = pred.astype(bool), truth.astype(bool)
    if p.shape != t.shape:
        raise ValueError(f"Prediction {p.shape} and ground truth {t.shape} must have the same shape")
    tp = int((p & t).sum()); fp = int((p & ~t).sum()); fn = int((~p & t).sum()); tn = int((~p & ~t).sum())
    return {
        "dice": (2 * tp + eps) / (2 * tp + fp + fn + eps),
        "iou": (tp + eps) / (tp + fp + fn + eps),
        "pixel_precision": tp / (tp + fp + eps),
        "pixel_recall": tp / (tp + fn + eps),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
    }


# ---------------- verified recovery metrics ----------------
def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def casia_metrics() -> dict:
    meta = _read_json(settings.METRICS_DIR / CASIA.metrics_file) or {}
    cm = meta.get("confusion_matrix")
    out = {"source": f"config/metrics/{CASIA.metrics_file}", **meta}
    if cm:
        (tn, fp), (fn, tp) = cm
        n = tn + fp + fn + tp
        # Derived arithmetically from the verified confusion matrix
        out["derived"] = {
            "test_samples": n,
            "Authentic": {"precision": tn / (tn + fn), "recall": tn / (tn + fp), "support": tn + fp},
            "Tampered": {"precision": tp / (tp + fp), "recall": tp / (tp + fn), "support": fn + tp},
            "specificity": tn / (tn + fp),
            "false_positive_rate": fp / (tn + fp),
            "false_negative_rate": fn / (fn + tp),
        }
        for c in ("Authentic", "Tampered"):
            d = out["derived"][c]
            d["f1"] = 2 * d["precision"] * d["recall"] / (d["precision"] + d["recall"])
    return out


def doctamper_metrics(version: str | None = None) -> dict:
    cfg = get_doctamper_config(version)
    meta = _read_json(settings.METRICS_DIR / cfg.metrics_file) or {}
    return {"source": f"config/metrics/{cfg.metrics_file}", **meta}


def doctamper_history(version: str | None = None) -> pd.DataFrame | None:
    cfg = get_doctamper_config(version)
    if not cfg.history_file:
        return None
    p = settings.METRICS_DIR / cfg.history_file
    return pd.read_csv(p) if p.exists() else None


# Optional artefacts produced by evaluation/*.py (never invented by the app)
def casia_roc_data() -> dict | None:
    return _read_json(settings.EVALUATION_RESULTS_DIR / "casia_test_roc.json")


def casia_format_breakdown() -> dict | None:
    return _read_json(settings.EVALUATION_RESULTS_DIR / "casia_test_by_format.json")


def doctamper_threshold_sweep(version: str | None = None) -> dict | None:
    cfg = get_doctamper_config(version)
    name = f"doctamper_{cfg.version}_threshold_sweep_validation.json"
    return _read_json(settings.METRICS_DIR / name) or _read_json(settings.EVALUATION_RESULTS_DIR / name)


def doctamper_verdict(version: str | None = None) -> dict | None:
    cfg = get_doctamper_config(version)
    return _read_json(settings.METRICS_DIR / cfg.verdict_file) if cfg.verdict_file else None


def v2_figures() -> list:
    d = settings.METRICS_DIR / "figures_v2"
    return sorted(d.glob("*.png")) if d.exists() else []


# ---------------- session analytics ----------------
def session_summary(history: list[dict]) -> dict:
    if not history:
        return {"documents": 0, "authentic": 0, "tampered": 0, "suspicious": 0, "no_evidence": 0,
                "unvalidated": 0, "avg_inference_ms": None, "avg_area": None}
    df = pd.DataFrame(history)
    verdict = df.get("doc_verdict", pd.Series([""] * len(df)))
    return {
        "documents": len(df),
        "authentic": int((df["casia_class"] == "Authentic").sum()),
        "tampered": int((df["casia_class"] == "Tampered").sum()),
        "suspicious": int((verdict == "Suspicious").sum()),
        "no_evidence": int((verdict == "No evidence of tampering").sum()),
        "unvalidated": int((df["domain_status"] != "in_domain").sum()),
        "avg_inference_ms": float(df["total_ms"].mean()),
        "avg_area": float(df["altered_area_percent"].mean()),
    }


def summarize_array(values) -> dict:
    a = np.asarray(values, dtype=float)
    return {"mean": float(a.mean()), "min": float(a.min()), "max": float(a.max())} if a.size else {}
