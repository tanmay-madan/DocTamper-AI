"""Download the trained checkpoints from Hugging Face Hub into models/checkpoints/.

    pip install huggingface_hub
    python scripts/download_weights.py --repo <hf-username>/doctamper-ai-weights

The repo id can also be set with the DOCTAMPER_HF_REPO environment variable.
Expected files in the Hugging Face repo (names match what tools/setup_checkpoints.py installs):
    casia_dual_stream_best.pth, doctamper_v1_best.pth, doctamper_v2_best.pth
plus the V2 metrics files (doctamper_v2_metrics.json, doctamper_v2_verdict.json, ...).
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = ["casia_dual_stream_best.pth", "doctamper_v1_best.pth", "doctamper_v2_best.pth"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.environ.get("DOCTAMPER_HF_REPO"), help="Hugging Face repo id")
    args = ap.parse_args()
    if not args.repo:
        print("Give --repo <user>/<name> or set DOCTAMPER_HF_REPO.", file=sys.stderr)
        return 2
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("Install first: pip install huggingface_hub", file=sys.stderr)
        return 2
    dest = ROOT / "models" / "checkpoints"
    dest.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        path = hf_hub_download(repo_id=args.repo, filename=name, local_dir=dest)
        print("downloaded", path)
    print("Done. Verify with: python tools/setup_checkpoints.py --verify-only")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
