"""Safe, strict checkpoint loading shared by both models."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


class CheckpointError(RuntimeError):
    pass


def file_sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    """Load a checkpoint with weights_only=True (no arbitrary code execution).

    Accepts either the training format {"model_state_dict": ..., ...} or a
    bare state_dict. Returns {"state_dict": ..., "meta": {...}}.
    """
    path = Path(path)
    if not path.is_file():
        raise CheckpointError(f"Checkpoint not found: {path}")
    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # pragma: no cover - depends on file
        raise CheckpointError(f"Could not read checkpoint {path.name}: {exc}") from exc

    if isinstance(obj, dict) and "model_state_dict" in obj:
        state_dict = obj["model_state_dict"]
        meta = {k: v for k, v in obj.items() if k not in ("model_state_dict", "optimizer_state_dict")}
    elif isinstance(obj, dict) and all(isinstance(v, torch.Tensor) for v in obj.values()):
        state_dict, meta = obj, {}
    else:
        raise CheckpointError(f"Unrecognised checkpoint structure in {path.name}")

    # Strip DataParallel prefixes if present.
    if any(k.startswith("module.") for k in state_dict):
        state_dict = {k.removeprefix("module."): v for k, v in state_dict.items()}
    return {"state_dict": state_dict, "meta": meta}


def strict_load(model: nn.Module, state_dict: dict[str, torch.Tensor], name: str) -> dict[str, Any]:
    """Load with strict=True and return a compatibility report."""
    model_keys = set(model.state_dict().keys())
    ckpt_keys = set(state_dict.keys())
    missing = sorted(model_keys - ckpt_keys)
    unexpected = sorted(ckpt_keys - model_keys)
    shape_mismatch = [
        k for k in model_keys & ckpt_keys if tuple(model.state_dict()[k].shape) != tuple(state_dict[k].shape)
    ]
    if missing or unexpected or shape_mismatch:
        raise CheckpointError(
            f"{name}: architecture/checkpoint mismatch -- missing={missing[:5]} "
            f"unexpected={unexpected[:5]} shape_mismatch={shape_mismatch[:5]}"
        )
    model.load_state_dict(state_dict, strict=True)
    return {
        "tensors": len(ckpt_keys),
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "strict": True,
    }
