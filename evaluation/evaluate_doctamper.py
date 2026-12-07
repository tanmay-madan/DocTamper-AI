"""
DocTamper U-Net evaluation on the original LMDB data.

  Validation threshold sweep (same 500 indices used in training, from split_indices.json):
      python evaluation/evaluate_doctamper.py --sweep
  Held-out test evaluation at the configured threshold (TestingSet LMDB, run once):
      python evaluation/evaluate_doctamper.py --test

LMDB folders are auto-detected under /kaggle/input (names containing TrainingSet / TestingSet),
exactly like the training notebook; override with --train-lmdb / --test-lmdb.

The threshold is NEVER tuned on the test set: --sweep uses validation indices only.
Metrics follow the notebook: per-image Dice/IoU averaged; pixel precision/recall pooled.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from tqdm.auto import tqdm  # noqa: E402

from config import settings  # noqa: E402
from config.model_config import get_doctamper_config  # noqa: E402
from models.doctamper_model import split_outputs  # noqa: E402
from services.localization import DocTamperLocalizer  # noqa: E402


def find_lmdb(keyword: str, root: str = "/kaggle/input") -> str | None:
    hits = [cur for cur, _, files in os.walk(root) if "data.mdb" in files and keyword.lower() in os.path.basename(cur).lower()]
    if len(hits) > 1:
        raise RuntimeError(f"Ambiguous LMDB for {keyword}: {hits}")
    return hits[0] if hits else None


def decode(txn, idx):
    img_b = txn.get(f"image-{idx:09d}".encode()); m_b = txn.get(f"label-{idx:09d}".encode())
    if img_b is None or m_b is None:
        raise ValueError(f"Missing sample {idx}")
    img = cv2.cvtColor(cv2.imdecode(np.frombuffer(img_b, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    mask = (cv2.imdecode(np.frombuffer(m_b, np.uint8), cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8)
    return img, mask


@torch.inference_mode()
def predict_batch(loc: DocTamperLocalizer, imgs, amp: bool):
    x = torch.cat([loc._to_tensor(i) for i in imgs]).to(loc.device)  # native size, as in the notebook
    with torch.autocast(device_type=loc.device.type, dtype=torch.float16, enabled=amp and loc.device.type == "cuda"):
        logits, _ = split_outputs(loc.model(x))      # V2 also returns patch logits
    return torch.sigmoid(logits.float())[:, 0].cpu().numpy()


def run(env, indices, loc, thresholds, batch_size, amp):
    k = len(thresholds)
    dice_sum = np.zeros(k); iou_sum = np.zeros(k); tp = np.zeros(k); fp = np.zeros(k); fn = np.zeros(k); tn = np.zeros(k)
    n = 0
    with env.begin(buffers=False) as txn:
        for i in tqdm(range(0, len(indices), batch_size)):
            pairs = [decode(txn, j) for j in indices[i:i + batch_size]]
            probs = predict_batch(loc, [p[0] for p in pairs], amp)
            for prob, (_, gt) in zip(probs, pairs):
                g = gt.astype(bool)
                for t_i, t in enumerate(thresholds):
                    p = prob >= t
                    inter = np.count_nonzero(p & g); ps = np.count_nonzero(p); gs = np.count_nonzero(g)
                    dice_sum[t_i] += (2 * inter + 1e-7) / (ps + gs + 1e-7)
                    iou_sum[t_i] += (inter + 1e-7) / (ps + gs - inter + 1e-7)
                    tp[t_i] += inter; fp[t_i] += ps - inter; fn[t_i] += gs - inter; tn[t_i] += g.size - ps - gs + inter
                n += 1
    return {"n": n, "dice": (dice_sum / n).tolist(), "iou": (iou_sum / n).tolist(),
            "pixel_precision": (tp / np.maximum(tp + fp, 1)).tolist(), "pixel_recall": (tp / np.maximum(tp + fn, 1)).tolist(),
            "TP": tp.tolist(), "FP": fp.tolist(), "FN": fn.tolist(), "TN": tn.tolist()}


def main():
    import lmdb

    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", action="store_true", help="validation threshold sweep")
    ap.add_argument("--test", action="store_true", help="held-out test evaluation at the configured threshold")
    ap.add_argument("--version", default=None)
    ap.add_argument("--train-lmdb"); ap.add_argument("--test-lmdb")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-amp", action="store_true", help="disable fp16 autocast (training/eval notebook used it on GPU)")
    args = ap.parse_args()
    if not (args.sweep or args.test):
        ap.error("choose --sweep and/or --test")

    cfg = get_doctamper_config(args.version)
    loc = DocTamperLocalizer(cfg)
    print("Model:", loc.info())
    out_dir = settings.EVALUATION_RESULTS_DIR; out_dir.mkdir(parents=True, exist_ok=True)
    open_env = lambda p: lmdb.open(p, readonly=True, lock=False, readahead=False, meminit=False, max_readers=64)  # noqa: E731

    if args.sweep:
        path = args.train_lmdb or find_lmdb("TrainingSet")
        if not path:
            sys.exit("TrainingSet LMDB not found. Attach the DocTamper dataset or pass --train-lmdb.")
        split = json.loads((settings.METRICS_DIR / f"doctamper_{cfg.version}_split_indices.json").read_text())
        if cfg.version != "v1":
            print("Note: V2's validation sweep is already in its recovery ZIP; recomputing it on V2's validation indices.")
        idx = split["validation_indices"][: args.limit]
        thresholds = [round(t, 2) for t in np.arange(0.10, 0.951, 0.05)]
        res = run(open_env(path), idx, loc, thresholds, args.batch_size, not args.no_amp)
        best = int(np.argmax(res["dice"]))
        res.update({"threshold": thresholds, "split": "validation", "best_threshold_by_dice": thresholds[best],
                    "note": "Validation indices from split_indices.json (seed 42). Extends the training grid to 0.95."})
        (out_dir / f"doctamper_{cfg.version}_threshold_sweep_validation.json").write_text(json.dumps(res, indent=2))
        for t, d, j in zip(thresholds, res["dice"], res["iou"]):
            print(f"t={t:.2f}  dice={d:.4f}  iou={j:.4f}")
        print("Best validation threshold by Dice:", thresholds[best],
              "(configured:", cfg.threshold, ") - change config only after reviewing; never tune on test.")

    if args.test:
        path = args.test_lmdb or find_lmdb("TestingSet")
        if not path:
            sys.exit("TestingSet LMDB not found.")
        env = open_env(path)
        with env.begin() as txn:
            count = int(txn.get(b"num-samples").decode())
        idx = list(range(count))[: args.limit]
        res = run(env, idx, loc, [cfg.threshold], args.batch_size, not args.no_amp)
        flat = {k: (v[0] if isinstance(v, list) else v) for k, v in res.items()}
        flat.update({"threshold": cfg.threshold, "split": "test"})
        (out_dir / f"doctamper_{cfg.version}_test_metrics_reproduced.json").write_text(json.dumps(flat, indent=2))
        print(json.dumps(flat, indent=2))


if __name__ == "__main__":
    main()
