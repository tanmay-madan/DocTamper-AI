import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DATA = ROOT / "tests" / "data"


@pytest.fixture(scope="session", autouse=True)
def samples():
    """Synthetic samples are generated on demand (not real documents; see tools/make_test_samples.py)."""
    if not (DATA / "two_page_document.pdf").exists():
        from tools.make_test_samples import main
        main(DATA)
    return DATA


@pytest.fixture(scope="session")
def classifier():
    from services.classification import CasiaClassifier
    return CasiaClassifier()


@pytest.fixture(scope="session")
def localizer():
    from services.localization import DocTamperLocalizer
    return DocTamperLocalizer()


def read(name: str) -> bytes:
    return (DATA / name).read_bytes()


# ---- skip checkpoint-dependent tests when the trained weights are not installed (e.g. in CI) ----
NEEDS_WEIGHTS = {"classifier", "localizer", "v2_localizer"}


def _weights_present() -> bool:
    d = ROOT / "models" / "checkpoints"
    return (d / "casia_dual_stream_best.pth").exists() and (d / "doctamper_v1_best.pth").exists()


def pytest_collection_modifyitems(config, items):
    if _weights_present():
        return
    skip = pytest.mark.skip(reason="trained checkpoints not installed (run scripts/download_weights.py)")
    for item in items:
        mod = item.module.__name__.rsplit(".", 1)[-1]
        if NEEDS_WEIGHTS & set(item.fixturenames) or (mod in ("test_models", "test_v2") and "caution" not in item.name):
            item.add_marker(skip)
