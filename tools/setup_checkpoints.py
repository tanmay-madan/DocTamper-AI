"""
Locate the recovery files (ZIPs or already-extracted folders), place the checkpoints where the
app expects them, and verify them (strict load + one inference on each model).

    python tools/setup_checkpoints.py --search-root /kaggle/input
    python tools/setup_checkpoints.py --casia-zip DocTamperAI_Recovery-CASIA.zip \
                                      --doctamper-zip DocTamperAI_Segmentation_Recovery.zip
    python tools/setup_checkpoints.py --v2-zip DocTamperAI_V2_Recovery.zip      # install DocTamper V2
    python tools/setup_checkpoints.py --verify-only
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CKPT_DIR = ROOT / "models" / "checkpoints"
TARGETS = {
    "casia_dual_stream_best.pth": "casia_dual_stream_best.pth",
    "doctamper_resnet34_unet_best.pth": "doctamper_v1_best.pth",
}
EXPECTED_SHA_PREFIX = {
    "casia_dual_stream_best.pth": "d0f88792bf308e53",
    "doctamper_v1_best.pth": "5d197cf93bbe13a2",
}


METRICS_DIR = ROOT / "config" / "metrics"
V2_METRIC_FILES = {"doctamper_v2_metrics.json", "doctamper_v2_verdict.json", "doctamper_v2_training_history.csv",
                   "doctamper_v2_threshold_sweep_validation.json", "doctamper_v2_split_indices.json"}


def _v2_destination(name: str, member: str) -> Path | None:
    if name == "doctamper_v2_best.pth":
        return CKPT_DIR / name
    if name in V2_METRIC_FILES:
        return METRICS_DIR / name
    if member.replace("\\", "/").startswith("figures/") and name.endswith(".png"):
        return METRICS_DIR / "figures_v2" / name
    return None


def extract_from_zip(zip_path: Path) -> list[str]:
    placed = []
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            base = Path(info.filename).name
            dest = _v2_destination(base, info.filename)
            if dest is not None:
                dest.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info) as src, open(dest, "wb") as dst:
                    shutil.copyfileobj(src, dst, 1 << 20)
                placed.append(str(dest.relative_to(ROOT)))
                continue
            if base in TARGETS:
                CKPT_DIR.mkdir(parents=True, exist_ok=True)
                with z.open(info) as src, open(CKPT_DIR / TARGETS[base], "wb") as dst:
                    shutil.copyfileobj(src, dst, 1 << 20)
                placed.append(TARGETS[base])
    return placed


def search(root: Path) -> list[str]:
    placed = []
    for cur, _, files in os.walk(root):
        for f in files:
            p = Path(cur) / f
            if f in TARGETS and not (CKPT_DIR / TARGETS[f]).exists():
                CKPT_DIR.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, CKPT_DIR / TARGETS[f]); placed.append(TARGETS[f])
            elif f.lower().endswith(".zip") and "recovery" in f.lower():
                placed += extract_from_zip(p)
            elif _v2_destination(f, f) is not None and "figures" not in cur:
                dest = _v2_destination(f, f)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dest); placed.append(str(dest.relative_to(ROOT)))
    return placed


def verify() -> bool:
    import numpy as np
    from PIL import Image

    from models.checkpoint_utils import file_sha256
    from services.classification import CasiaClassifier
    from services.localization import DocTamperLocalizer

    ok = True
    for name, prefix in EXPECTED_SHA_PREFIX.items():
        p = CKPT_DIR / name
        if not p.exists():
            print(f"[MISSING] {p}"); ok = False; continue
        sha = file_sha256(p)
        flag = "OK" if sha.startswith(prefix) else "DIFFERENT FILE (expected for a new version)"
        print(f"[{flag}] {name}  {p.stat().st_size / 1e6:.1f} MB  sha256 {sha[:16]}")
    if not ok:
        return False
    img = Image.fromarray((np.random.default_rng(0).random((600, 800, 3)) * 255).astype("uint8"))
    c = CasiaClassifier(); r = c.predict(img)
    print("CASIA    :", c.info()); print("  test inference ->", r.predicted_class, {k: round(v, 4) for k, v in r.scores.items()})
    d = DocTamperLocalizer(); lr = d.predict(img)
    p = lr.probability_map
    print("DocTamper:", d.info())
    print(f"  test inference -> prob map {p.shape}, range [{p.min():.3f}, {p.max():.3f}], {lr.inference_ms:.0f} ms")
    assert p.shape == (600, 800) and 0 <= p.min() <= p.max() <= 1

    from config.model_config import get_doctamper_config, v2_installed
    if v2_installed():
        cfg = get_doctamper_config("v2")
        d2 = DocTamperLocalizer(cfg)
        lr2 = d2.predict(img, mode="tiled"); pv = d2.patch_verdict(img)
        print("DocTamper V2:", d2.info())
        print(f"  test inference -> map {lr2.probability_map.shape}, verdict {pv.label if pv else None} "
              f"(score {pv.score if pv else float('nan'):.3f}, threshold {cfg.cls_threshold})")
        meta = json.loads((METRICS_DIR / "doctamper_v2_metrics.json").read_text())
        if meta.get("smoke_test"):
            print("  WARNING: these V2 files come from a smoke test, not a real training run.")
    else:
        print("DocTamper V2 not installed (optional). Run kaggle/DocTamperAI_V2_Training.ipynb, then pass its ZIP.")
    print("Checkpoint verification passed.")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--search-root")
    ap.add_argument("--casia-zip"); ap.add_argument("--doctamper-zip")
    ap.add_argument("--v2-zip", help="DocTamperAI_V2_Recovery.zip from the V2 training notebook")
    ap.add_argument("--verify-only", action="store_true")
    a = ap.parse_args()
    if not a.verify_only:
        placed = []
        for z in (a.casia_zip, a.doctamper_zip, a.v2_zip):
            if z:
                placed += extract_from_zip(Path(z))
        if a.search_root:
            placed += search(Path(a.search_root))
        print("Placed:", sorted(set(placed)) or "nothing new")
    sys.exit(0 if verify() else 1)


if __name__ == "__main__":
    main()
