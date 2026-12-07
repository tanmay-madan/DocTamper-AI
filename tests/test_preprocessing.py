"""Input loading, ELA, document screening."""
import io

import numpy as np
import pytest
from PIL import Image

from services.document_validation import validate_document
from services.ela_processing import generate_ela_image
from services.preprocessing import InputError, load_input

from .conftest import read


@pytest.mark.parametrize("name,fmt", [("authentic_document.jpg", "JPEG"), ("authentic_document.png", "PNG"),
                                      ("illustration.png", "PNG")])
def test_load_supported_images(name, fmt):
    li = load_input(read(name), name)
    assert li.image.mode == "RGB" and li.source_format == fmt


def test_load_webp_and_tiff():
    img = Image.new("RGBA", (120, 90), (10, 20, 30, 128))
    for fmt, ext in [("WEBP", "webp"), ("TIFF", "tiff")]:
        buf = io.BytesIO(); img.save(buf, fmt)
        li = load_input(buf.getvalue(), f"x.{ext}")
        assert li.image.mode == "RGB" and li.source_format == fmt


def test_load_pdf_pages():
    li = load_input(read("two_page_document.pdf"), "two_page_document.pdf", pdf_page=1)
    assert li.is_pdf and li.pdf_page == 2 and li.pdf_page_count == 2
    with pytest.raises(InputError):
        load_input(read("two_page_document.pdf"), "two_page_document.pdf", pdf_page=5)


@pytest.mark.parametrize("name", ["corrupted.jpg", "not_an_image.png"])
def test_corrupted_files_rejected(name):
    with pytest.raises(InputError):
        load_input(read(name), name)


def test_unsupported_extension_rejected():
    with pytest.raises(InputError, match="Unsupported"):
        load_input(read("unsupported.gif"), "unsupported.gif")


def test_empty_and_tiny_rejected():
    with pytest.raises(InputError):
        load_input(b"", "a.png")
    buf = io.BytesIO(); Image.new("RGB", (10, 10)).save(buf, "PNG")
    with pytest.raises(InputError, match="too small"):
        load_input(buf.getvalue(), "a.png")


def test_large_image_loads():
    li = load_input(read("large_document.jpg"), "large_document.jpg")
    assert li.width * li.height > 30_000_000


def test_ela_matches_training_definition():
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 255, (64, 80, 3), dtype=np.uint8))
    ela = generate_ela_image(img)
    assert ela.size == img.size and ela.mode == "RGB"
    assert max(c[1] for c in ela.getextrema()) >= 254   # brightness scaled so max diff -> ~255 (PIL rounding)


def test_ela_flat_image_is_zero():
    ela = generate_ela_image(Image.new("RGB", (64, 64), (128, 128, 128)))
    assert max(c[1] for c in ela.getextrema()) <= 1


@pytest.mark.parametrize("name,decl,expected", [
    ("authentic_document.jpg", "scanned", "in_domain"),
    ("large_document.jpg", "scanned", "in_domain"),
    ("authentic_document.jpg", "unknown", "uncertain"),
    ("ordinary_photo.jpg", "scanned", "out_of_domain"),
    ("illustration.png", "unknown", "out_of_domain"),
    ("illustration.png", "scanned", "out_of_domain"),
    ("authentic_document.jpg", "photo", "out_of_domain"),
])
def test_document_screening(name, decl, expected):
    li = load_input(read(name), name)
    assert validate_document(li.image, decl).status == expected
