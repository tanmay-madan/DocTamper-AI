"""CASIA Dual-Stream CNN inference service."""
from __future__ import annotations

import time
from dataclasses import dataclass

import torch
from PIL import Image
from torchvision import transforms

from config.model_config import CASIA, CasiaConfig
from models.casia_model import build_casia_model
from models.checkpoint_utils import file_sha256, load_checkpoint, strict_load
from services.device import get_device
from services.ela_processing import ela_statistics, generate_ela_image


@dataclass
class ClassificationResult:
    predicted_index: int
    predicted_class: str
    scores: dict[str, float]          # softmax outputs (model scores, NOT calibrated probabilities)
    logits: list[float]
    top_score: float
    margin: float                     # |score_tampered - score_authentic|
    ela_image: Image.Image            # enhanced ELA at full resolution (for display)
    ela_stats: dict
    inference_ms: float

    def to_dict(self) -> dict:
        return {
            "predicted_index": self.predicted_index,
            "predicted_class": self.predicted_class,
            "softmax_scores": {k: round(v, 6) for k, v in self.scores.items()},
            "logits": [round(x, 6) for x in self.logits],
            "top_score": round(self.top_score, 6),
            "score_margin": round(self.margin, 6),
            "ela_statistics": self.ela_stats,
            "inference_ms": round(self.inference_ms, 1),
        }


class CasiaClassifier:
    def __init__(self, config: CasiaConfig = CASIA, device: torch.device | None = None):
        self.config = config
        self.device = device or get_device()
        ckpt = load_checkpoint(config.checkpoint)
        self.model = build_casia_model(config.architecture, num_classes=len(config.class_names))
        self.load_report = strict_load(self.model, ckpt["state_dict"], config.name)
        self.checkpoint_meta = ckpt["meta"]
        self.checkpoint_sha256 = file_sha256(config.checkpoint)
        self.model.to(self.device).eval()

        # Exactly the training eval transforms: Resize((224,224)) + ToTensor()
        tf = [transforms.Resize((config.image_size, config.image_size)), transforms.ToTensor()]
        if config.normalize_mean is not None:
            tf.append(transforms.Normalize(config.normalize_mean, config.normalize_std))
        self.rgb_transform = transforms.Compose(tf)
        self.ela_transform = transforms.Compose(tf)

    def preprocess(self, image: Image.Image) -> tuple[torch.Tensor, torch.Tensor, Image.Image]:
        image = image.convert("RGB")
        ela = generate_ela_image(image, self.config.ela_quality)  # before resizing (as in training)
        rgb_t = self.rgb_transform(image).unsqueeze(0)
        ela_t = self.ela_transform(ela).unsqueeze(0)
        return rgb_t, ela_t, ela

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> ClassificationResult:
        start = time.perf_counter()
        rgb_t, ela_t, ela = self.preprocess(image)
        assert rgb_t.shape == (1, 3, self.config.image_size, self.config.image_size)
        assert ela_t.shape == rgb_t.shape
        logits = self.model(rgb_t.to(self.device), ela_t.to(self.device)).float().cpu()[0]
        probs = torch.softmax(logits, dim=0)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000

        idx = int(torch.argmax(probs).item())
        scores = {name: float(probs[i]) for i, name in enumerate(self.config.class_names)}
        return ClassificationResult(
            predicted_index=idx,
            predicted_class=self.config.class_names[idx],
            scores=scores,
            logits=logits.tolist(),
            top_score=float(probs[idx]),
            margin=float(abs(probs[1] - probs[0])),
            ela_image=ela,
            ela_stats=ela_statistics(image, self.config.ela_quality),
            inference_ms=elapsed,
        )

    def info(self) -> dict:
        return {
            "name": self.config.name,
            "version": self.config.version,
            "architecture": self.config.architecture,
            "checkpoint": self.config.checkpoint.split("/")[-1],
            "checkpoint_sha256": self.checkpoint_sha256[:16],
            "checkpoint_epoch": self.checkpoint_meta.get("epoch"),
            "checkpoint_val_f1": self.checkpoint_meta.get("val_f1"),
            "input_size": f"{self.config.image_size}x{self.config.image_size}",
            "ela_quality": self.config.ela_quality,
            "device": str(self.device),
            **self.load_report,
        }
