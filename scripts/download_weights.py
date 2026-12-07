"""Download the trained checkpoints from the GitHub Release into models/checkpoints/.

    python scripts/download_weights.py

Uses only the standard library. Override the release with --base-url if you host the files elsewhere.
Files: casia_dual_stream_best.pth, doctamper_v1_best.pth, doctamper_v2_best.pth (about 390 MB in total).
"""
import argparse
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = "https://github.com/tanmay-madan/DocTamper-AI/releases/download/v1.0"
# local name -> name of the asset on the release (GitHub stored the V1 file as doctamper_v1_best.1.pth)
FILES = {
    "casia_dual_stream_best.pth": "casia_dual_stream_best.pth",
    "doctamper_v1_best.pth": "doctamper_v1_best.1.pth",
    "doctamper_v2_best.pth": "doctamper_v2_best.pth",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=BASE, help="folder URL that holds the checkpoint files")
    args = ap.parse_args()
    dest = ROOT / "models" / "checkpoints"
    dest.mkdir(parents=True, exist_ok=True)
    for local, remote in FILES.items():
        target = dest / local
        if target.exists() and target.stat().st_size > 0:
            print("already there:", target.name)
            continue
        url = f"{args.base_url}/{remote}"
        print("downloading", url)
        try:
            urllib.request.urlretrieve(url, target)
        except Exception as exc:  # network or 404
            target.unlink(missing_ok=True)
            print(f"failed: {exc}", file=sys.stderr)
            return 1
    print("Done. Verify with: python tools/setup_checkpoints.py --verify-only")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
