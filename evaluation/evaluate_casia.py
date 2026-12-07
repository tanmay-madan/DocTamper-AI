"""
Re-evaluate the CASIA checkpoint on the saved TEST split and export ROC / per-format data.

Needs the CASIA dataset (Kaggle: sophatvathana/casia-dataset). The split CSVs store Kaggle paths;
use --casia-root if the dataset lives elsewhere.

    python evaluation/evaluate_casia.py
    python evaluation/evaluate_casia.py --casia-root /path/to/casia-dataset --split test

Writes (read automatically by the Model Performance page):
    evaluation/results/casia_test_roc.json
    evaluation/results/casia_test_by_format.json
    evaluation/results/casia_test_metrics_reproduced.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,  # noqa: E402
                             roc_auc_score, roc_curve)
from tqdm.auto import tqdm  # noqa: E402

from config import settings  # noqa: E402
from services.classification import CasiaClassifier  # noqa: E402

KAGGLE_ROOT = "/kaggle/input/datasets/sophatvathana/casia-dataset"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["test", "validation"])
    ap.add_argument("--casia-root", default=None, help="Replace the Kaggle dataset root stored in the CSV")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None, help="Debug: evaluate only N images")
    args = ap.parse_args()

    df = pd.read_csv(ROOT / f"config/metrics/casia_splits/casia_{args.split}_split.csv")
    if args.casia_root:
        df["filepath"] = df["filepath"].str.replace(KAGGLE_ROOT, args.casia_root.rstrip("/"), regex=False)
    if args.limit:
        df = df.head(args.limit)
    missing = [p for p in df["filepath"] if not Path(p).exists()]
    if missing:
        sys.exit(f"{len(missing)} image(s) not found, e.g. {missing[0]}. Attach the CASIA dataset or pass --casia-root.")

    clf = CasiaClassifier()
    print("Model:", clf.info())
    probs, preds = [], []
    rows = list(df.itertuples())
    with torch.inference_mode():
        for i in tqdm(range(0, len(rows), args.batch_size), desc=f"CASIA {args.split}"):
            rgbs, elas = [], []
            for r in rows[i:i + args.batch_size]:
                rgb_t, ela_t, _ = clf.preprocess(Image.open(r.filepath).convert("RGB"))
                rgbs.append(rgb_t); elas.append(ela_t)
            out = clf.model(torch.cat(rgbs).to(clf.device), torch.cat(elas).to(clf.device)).float()
            p = torch.softmax(out, 1).cpu().numpy()
            probs.extend(p[:, 1]); preds.extend(p.argmax(1))
    y = df["label_id"].to_numpy(); probs = np.array(probs); preds = np.array(preds)

    metrics = {
        "split": args.split, "n": int(len(y)),
        "accuracy": accuracy_score(y, preds), "precision": precision_score(y, preds, zero_division=0),
        "recall": recall_score(y, preds, zero_division=0), "f1": f1_score(y, preds, zero_division=0),
        "roc_auc": roc_auc_score(y, probs), "confusion_matrix": confusion_matrix(y, preds).tolist(),
        "reference_from_recovery_metadata": json.loads((settings.METRICS_DIR / "casia_v1_metadata.json").read_text()),
    }
    print(json.dumps({k: v for k, v in metrics.items() if k != "reference_from_recovery_metadata"}, indent=2))

    fpr, tpr, thr = roc_curve(y, probs)
    out_dir = settings.EVALUATION_RESULTS_DIR; out_dir.mkdir(parents=True, exist_ok=True)
    if args.split == "test" and not args.limit:
        (out_dir / "casia_test_roc.json").write_text(json.dumps(
            {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "thresholds": np.nan_to_num(thr, posinf=1.0).tolist(),
             "auc": metrics["roc_auc"], "n": metrics["n"]}))
    df["pred"] = preds; df["tampered_score"] = probs
    by_fmt = []
    for (fmt, label), g in df.groupby(["format", "label"]):
        by_fmt.append({"format": fmt, "label": label, "n": len(g), "accuracy": float((g["pred"] == g["label_id"]).mean()),
                       "mean_tampered_score": float(g["tampered_score"].mean())})
    if not args.limit:
        (out_dir / f"casia_{args.split}_by_format.json").write_text(json.dumps({"rows": by_fmt}, indent=2))
    (out_dir / f"casia_{args.split}_metrics_reproduced.json").write_text(json.dumps(metrics, indent=2, default=float))
    print(pd.DataFrame(by_fmt).to_string(index=False))
    print("Results written to", out_dir)


if __name__ == "__main__":
    main()
