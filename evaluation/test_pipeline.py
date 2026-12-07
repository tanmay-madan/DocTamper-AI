"""
End-to-end smoke test of the full pipeline on the scenario set (no dataset needed).

    python evaluation/test_pipeline.py [--mode resize|tiled]

Scenarios use SYNTHETIC inputs from tools/make_test_samples.py. Dice/IoU for the synthetic
tampered pages are reported only to prove the metric path works; they are NOT accuracy claims
(the synthetic edits are unlike DocTamper's real manipulations).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from config import settings  # noqa: E402
from services.classification import CasiaClassifier  # noqa: E402
from services.localization import DocTamperLocalizer  # noqa: E402
from services.metrics import segmentation_metrics  # noqa: E402
from services.pipeline import analyze  # noqa: E402
from services.preprocessing import InputError, load_input  # noqa: E402
from services.report_generator import full_resolution_png, generate_pdf_report, json_bytes  # noqa: E402

DATA = ROOT / "tests" / "data"
SCENARIOS = [
    ("Authentic document", "authentic_document.jpg", "scanned"),
    ("Authentic document (lossless PNG)", "authentic_document.png", "scanned"),
    ("Tampered document", "tampered_document.jpg", "scanned"),
    ("Small manipulation", "small_tamper_document.jpg", "scanned"),
    ("PDF page", "two_page_document.pdf", "pdf"),
    ("Ordinary photograph", "ordinary_photo.jpg", "unknown"),
    ("Unrelated illustration", "illustration.png", "unknown"),
    ("Large image (A4 @ 600 DPI)", "large_document.jpg", "scanned"),
    ("Corrupted file", "corrupted.jpg", "unknown"),
    ("Unsupported format", "unsupported.gif", "unknown"),
    ("Non-image with image extension", "not_an_image.png", "unknown"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="resize", choices=["resize", "tiled"])
    args = ap.parse_args()
    if not (DATA / "two_page_document.pdf").exists():
        from tools.make_test_samples import main as make
        make(DATA)

    clf, loc = CasiaClassifier(), DocTamperLocalizer()
    print("CASIA    :", clf.info())
    print("DocTamper:", loc.info())
    rows = []
    for label, name, decl in SCENARIOS:
        row = {"scenario": label, "file": name}
        try:
            li = load_input((DATA / name).read_bytes(), name)
            rec = analyze(li, clf, loc, declaration=decl, mode=args.mode)
            s = rec.stats()
            row.update(status="ok", domain=rec.validation.status, headline=rec.verdict,
                       casia=f"{rec.classification.predicted_class} ({rec.classification.top_score:.3f})",
                       area_pct=round(s["altered_area_percent"], 3), max_p=round(s["max_probability"], 3),
                       seconds=round(rec.timings_ms["total"] / 1000, 2))
            gt = DATA / name.replace(".jpg", "_gt.png")
            if name.endswith(".jpg") and gt.exists():
                g = np.asarray(Image.open(gt).convert("L")) > 0
                m = segmentation_metrics(rec.raw_mask().astype(bool), g)
                row.update(synthetic_dice=round(m["dice"], 4), synthetic_iou=round(m["iou"], 4),
                           synthetic_precision=round(m["pixel_precision"], 4), synthetic_recall=round(m["pixel_recall"], 4))
            assert generate_pdf_report(rec).startswith(b"%PDF")
            assert json.loads(json_bytes(rec))["report_id"] == rec.report_id
            for kind in ("mask", "heatmap", "overlay"):
                assert full_resolution_png(rec, kind)[:8] == b"\x89PNG\r\n\x1a\n"
            row["exports"] = "pdf+png+json ok"
        except InputError as exc:
            row.update(status="rejected (expected)" if name in ("corrupted.jpg", "unsupported.gif", "not_an_image.png")
                       else "REJECTED", reason=str(exc)[:90])
        rows.append(row)
        print(json.dumps(row))

    out = settings.EVALUATION_RESULTS_DIR / f"pipeline_smoke_test_{args.mode}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2))
    print("Saved", out)


if __name__ == "__main__":
    main()
