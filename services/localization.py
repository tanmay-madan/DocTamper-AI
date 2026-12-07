"""
DocTamper U-Net localization service.

Pipeline (as specified and as trained):
  RGB -> resize to 512x512 -> ToTensor [0,1] -> ImageNet normalise -> U-Net
      -> raw logits -> sigmoid (exactly once) -> probability map -> threshold -> binary mask

Two analysis modes:
  * "resize" (default) : whole image resized to 512x512, as stated in the checkpoint
                         metadata (image_size=512). Fast; fine detail on large pages is lost.
  * "tiled"            : 512x512 windows at native resolution (training images were 512x512
                         crops seen at native scale), overlapping windows averaged.
                         Slower; preserves small edits on large pages.
The probability map is always returned at original image resolution so that the
document, mask, heatmap and overlay are pixel-aligned.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from PIL import Image

from config import settings
from config.model_config import DocTamperConfig, get_doctamper_config
from models.checkpoint_utils import file_sha256, load_checkpoint, strict_load
from models.doctamper_model import build_doctamper_model, split_outputs
from services.compression_features import build_input
from services.device import get_device


@dataclass
class PatchVerdict:
    """Image-level evidence from the V2 patch head (one probability per 256x256 tile)."""
    tile_probs: np.ndarray            # rows x cols, probability that the tile contains tampering
    tile_size: int                    # in analysed-image pixels
    threshold: float
    image_size: tuple[int, int]       # (width, height) of the analysed image
    inference_ms: float

    @property
    def score(self) -> float:
        return float(self.tile_probs.max()) if self.tile_probs.size else 0.0

    @property
    def flagged(self) -> int:
        return int((self.tile_probs >= self.threshold).sum())

    @property
    def suspicious(self) -> bool:
        return self.score >= self.threshold

    @property
    def label(self) -> str:
        return "Suspicious" if self.suspicious else "No evidence of tampering"

    def to_dict(self) -> dict:
        return {
            "label": self.label, "score": round(self.score, 6), "threshold": self.threshold,
            "tiles_total": int(self.tile_probs.size), "tiles_flagged": self.flagged, "tile_size": self.tile_size,
            "tile_probabilities": np.round(self.tile_probs, 4).tolist(),
            "rule": "Suspicious if any tile probability >= threshold (threshold chosen on validation patches).",
        }


@dataclass
class LocalizationResult:
    probability_map: np.ndarray       # float32, HxW, range [0,1], aligned with the analysed image
    threshold: float
    mode: str
    model_input_size: tuple[int, int]
    tiles: int
    inference_ms: float
    logit_range: tuple[float, float]

    def mask(self, threshold: float | None = None) -> np.ndarray:
        t = self.threshold if threshold is None else threshold
        return (self.probability_map >= t).astype(np.uint8)


def probability_statistics(prob: np.ndarray, threshold: float) -> dict:
    mask = prob >= threshold
    altered = int(mask.sum())
    total = int(mask.size)
    return {
        "altered_pixels": altered,
        "total_pixels": total,
        "altered_area_percent": 100.0 * altered / total if total else 0.0,
        "min_probability": float(prob.min()),
        "max_probability": float(prob.max()),
        "mean_probability": float(prob.mean()),
        "median_probability": float(np.median(prob)),
        "threshold": float(threshold),
    }


class DocTamperLocalizer:
    def __init__(self, config: DocTamperConfig | None = None, device: torch.device | None = None):
        self.config = config or get_doctamper_config()
        self.device = device or get_device()
        ckpt = load_checkpoint(self.config.checkpoint)
        self.model = build_doctamper_model(self.config.architecture)
        self.load_report = strict_load(self.model, ckpt["state_dict"], self.config.name)
        self.checkpoint_meta = ckpt["meta"]
        self.checkpoint_sha256 = file_sha256(self.config.checkpoint)
        self.model.to(self.device).eval()
        if self.config.has_patch_head and self.config.cls_threshold is None:
            meta_thr = self.checkpoint_meta.get("cls_threshold")
            if meta_thr is not None:
                object.__setattr__(self.config, "cls_threshold", float(meta_thr))

    # ---------- preprocessing ----------
    def _to_tensor(self, rgb: np.ndarray) -> torch.Tensor:
        """uint8 HxWx3 -> 1xCxHxW: ImageNet-normalised RGB (== TF.to_tensor + TF.normalize),
        plus the 2 JPEG recompression channels for V2 (services/compression_features.py)."""
        x = build_input(np.ascontiguousarray(rgb), self.config.normalize_mean, self.config.normalize_std,
                        with_compression=self.config.input_compression)
        return torch.from_numpy(x).unsqueeze(0)

    def preprocess_resize(self, image: Image.Image) -> torch.Tensor:
        rgb = np.asarray(image.convert("RGB"))
        s = self.config.image_size
        interp = cv2.INTER_AREA if max(rgb.shape[:2]) > s else cv2.INTER_LINEAR
        resized = cv2.resize(rgb, (s, s), interpolation=interp)
        return self._to_tensor(resized)

    # ---------- inference ----------
    @torch.inference_mode()
    def _logits(self, batch: torch.Tensor) -> torch.Tensor:
        out, _ = split_outputs(self.model(batch.to(self.device)))
        out = out.float()
        assert out.shape[1] == 1 and out.shape[-2:] == batch.shape[-2:], f"Unexpected output {out.shape}"
        return out.cpu()

    @property
    def has_verdict(self) -> bool:
        return self.config.has_patch_head and self.config.cls_threshold is not None

    @torch.inference_mode()
    def patch_verdict(self, image: Image.Image, batch_size: int = 16) -> PatchVerdict | None:
        """Run the V2 patch head on non-overlapping tiles aligned to the 8x8 JPEG grid (as in training)."""
        if not self.has_verdict:
            return None
        start = time.perf_counter()
        rgb = np.asarray(image.convert("RGB"))
        H, W = rgb.shape[:2]
        s = self.config.patch_size
        rows, cols = max(1, int(np.ceil(H / s))), max(1, int(np.ceil(W / s)))
        ph, pw = rows * s - H, cols * s - W
        if ph or pw:
            border = cv2.BORDER_REFLECT_101 if min(H, W) > max(ph, pw) else cv2.BORDER_REPLICATE
            rgb = cv2.copyMakeBorder(rgb, 0, ph, 0, pw, border)
        coords = [(r, c) for r in range(rows) for c in range(cols)]
        probs = np.zeros((rows, cols), np.float32)
        for i in range(0, len(coords), batch_size):
            chunk = coords[i:i + batch_size]
            batch = torch.cat([self._to_tensor(rgb[r * s:(r + 1) * s, c * s:(c + 1) * s]) for r, c in chunk])
            _, logit = split_outputs(self.model(batch.to(self.device)))
            p = torch.sigmoid(logit.float()).cpu().numpy()
            for (r, c), v in zip(chunk, p):
                probs[r, c] = v
        return PatchVerdict(tile_probs=probs, tile_size=s, threshold=float(self.config.cls_threshold),
                            image_size=(W, H), inference_ms=(time.perf_counter() - start) * 1000)

    def predict(self, image: Image.Image, mode: str = "resize", tile_overlap: int = 64,
                batch_size: int = 4) -> LocalizationResult:
        start = time.perf_counter()
        w, h = image.size
        if mode == "resize":
            x = self.preprocess_resize(image)
            logits = self._logits(x)[0, 0]
            prob_small = torch.sigmoid(logits).numpy().astype(np.float32)  # sigmoid applied ONCE
            prob = cv2.resize(prob_small, (w, h), interpolation=cv2.INTER_LINEAR)
            lr = (float(logits.min()), float(logits.max()))
            tiles = 1
            model_in = (self.config.image_size, self.config.image_size)
        elif mode == "tiled":
            prob, lr, tiles = self._predict_tiled(image, tile_overlap, batch_size)
            model_in = (self.config.image_size, self.config.image_size)
        else:
            raise ValueError(f"Unknown mode '{mode}'")
        prob = np.clip(prob, 0.0, 1.0).astype(np.float32)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return LocalizationResult(
            probability_map=prob,
            threshold=self.config.threshold,
            mode=mode,
            model_input_size=model_in,
            tiles=tiles,
            inference_ms=(time.perf_counter() - start) * 1000,
            logit_range=lr,
        )

    def _predict_tiled(self, image: Image.Image, overlap: int, batch_size: int):
        rgb = np.asarray(image.convert("RGB"))
        H0, W0 = rgb.shape[:2]
        scale = 1.0
        if max(H0, W0) > settings.TILED_MAX_SIDE:
            scale = settings.TILED_MAX_SIDE / max(H0, W0)
            rgb = cv2.resize(rgb, (round(W0 * scale), round(H0 * scale)), interpolation=cv2.INTER_AREA)
        H, W = rgb.shape[:2]
        s = self.config.image_size
        stride = s - overlap
        # pad to at least one tile and to a whole number of strides (reflect keeps paper texture)
        ph = max(s, int(np.ceil((H - s) / stride)) * stride + s) if H > s else s
        pw = max(s, int(np.ceil((W - s) / stride)) * stride + s) if W > s else s
        padded = cv2.copyMakeBorder(rgb, 0, ph - H, 0, pw - W, cv2.BORDER_REFLECT_101 if min(H, W) > 1 else cv2.BORDER_REPLICATE)

        acc = np.zeros((ph, pw), np.float32)
        cnt = np.zeros((ph, pw), np.float32)
        coords = [(y, x) for y in range(0, ph - s + 1, stride) for x in range(0, pw - s + 1, stride)]
        lo, hi = np.inf, -np.inf
        for i in range(0, len(coords), batch_size):
            chunk = coords[i:i + batch_size]
            batch = torch.cat([self._to_tensor(padded[y:y + s, x:x + s]) for y, x in chunk])
            logits = self._logits(batch)
            lo, hi = min(lo, float(logits.min())), max(hi, float(logits.max()))
            probs = torch.sigmoid(logits)[:, 0].numpy()
            for (y, x), p in zip(chunk, probs):
                acc[y:y + s, x:x + s] += p
                cnt[y:y + s, x:x + s] += 1
        prob = (acc / np.maximum(cnt, 1))[:H, :W]
        if scale != 1.0:
            prob = cv2.resize(prob, (W0, H0), interpolation=cv2.INTER_LINEAR)
        return prob, (lo, hi), len(coords)

    def info(self) -> dict:
        return {
            "name": self.config.name,
            "version": self.config.version,
            "architecture": self.config.architecture,
            "checkpoint": self.config.checkpoint.split("/")[-1],
            "checkpoint_sha256": self.checkpoint_sha256[:16],
            "checkpoint_epoch": self.checkpoint_meta.get("epoch",
                                                         f"{self.checkpoint_meta.get('steps', '?')} steps"),
            "checkpoint_val_dice_at_0_5": self.checkpoint_meta.get("best_val_dice_at_0_5",
                                                                   self.checkpoint_meta.get("best_val_dice")),
            "input_size": f"{self.config.image_size}x{self.config.image_size}",
            "normalization": "ImageNet" + (" + JPEG recompression channels" if self.config.input_compression else ""),
            "threshold": self.config.threshold,
            "input_channels": 5 if self.config.input_compression else 3,
            "verdict_head": self.has_verdict,
            "verdict_threshold": self.config.cls_threshold,
            "device": str(self.device),
            **self.load_report,
        }
