"""Input loading and validation: images and PDF pages -> PIL RGB."""
from __future__ import annotations

import io
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageFile, UnidentifiedImageError

from config import settings

Image.MAX_IMAGE_PIXELS = settings.MAX_IMAGE_PIXELS
ImageFile.LOAD_TRUNCATED_IMAGES = False  # truncated files must fail, not be silently padded

LOSSY_FORMATS = {"JPEG", "MPO", "WEBP"}  # WEBP may be lossless; reported as "possibly lossy"


class InputError(ValueError):
    """Raised for unsupported, corrupted or oversized inputs (message is user-facing)."""


@dataclass
class LoadedInput:
    image: Image.Image             # RGB, original resolution (no EXIF rotation -- matches training)
    filename: str
    source_format: str             # PNG / JPEG / TIFF / WEBP / PDF
    file_size_bytes: int
    width: int
    height: int
    mode_before_rgb: str
    is_pdf: bool = False
    pdf_page: int | None = None
    pdf_page_count: int | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def compression(self) -> str:
        if self.is_pdf:
            return "rendered (lossless raster)"
        if self.source_format in ("JPEG", "MPO"):
            return "lossy (JPEG)"
        if self.source_format == "WEBP":
            return "WEBP (lossy or lossless)"
        return "lossless"

    def info(self) -> dict:
        return {
            "filename": self.filename,
            "format": self.source_format,
            "size_kb": round(self.file_size_bytes / 1024, 1),
            "width": self.width,
            "height": self.height,
            "megapixels": round(self.width * self.height / 1e6, 2),
            "original_mode": self.mode_before_rgb,
            "compression": self.compression,
            "pdf_page": self.pdf_page,
            "pdf_page_count": self.pdf_page_count,
        }


def _extension(filename: str) -> str:
    return filename.rsplit(".", 1)[-1].lower() if "." in filename else ""


def pdf_page_count(data: bytes) -> int:
    import pymupdf as fitz

    try:
        with fitz.open(stream=data, filetype="pdf") as doc:
            return doc.page_count
    except Exception as exc:
        raise InputError(f"The PDF could not be opened (corrupted or encrypted): {exc}") from exc


def render_pdf_page(data: bytes, page_index: int = 0, dpi: int = settings.PDF_RENDER_DPI) -> Image.Image:
    import pymupdf as fitz

    try:
        with fitz.open(stream=data, filetype="pdf") as doc:
            if doc.needs_pass:
                raise InputError("The PDF is password-protected.")
            if doc.page_count == 0:
                raise InputError("The PDF has no pages.")
            if not 0 <= page_index < doc.page_count:
                raise InputError(f"Page {page_index + 1} does not exist (PDF has {doc.page_count} pages).")
            page = doc.load_page(page_index)
            zoom = dpi / 72.0
            pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False, colorspace=fitz.csRGB)
            if pix.width * pix.height > settings.MAX_IMAGE_PIXELS:
                raise InputError("The rendered PDF page is too large. Try a lower DPI.")
            return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    except InputError:
        raise
    except Exception as exc:
        raise InputError(f"The PDF page could not be rendered: {exc}") from exc


def load_input(data: bytes, filename: str, pdf_page: int = 0) -> LoadedInput:
    """Validate and decode an uploaded file. Raises InputError with a clear message."""
    if not data:
        raise InputError("The file is empty.")
    if len(data) > settings.MAX_UPLOAD_MB * 1024 * 1024:
        raise InputError(f"The file exceeds the {settings.MAX_UPLOAD_MB} MB limit.")

    ext = _extension(filename)
    if ext not in settings.SUPPORTED_EXTENSIONS:
        raise InputError(
            f"Unsupported file type '.{ext or '?'}'. Supported: "
            + ", ".join(f".{e}" for e in settings.SUPPORTED_EXTENSIONS)
        )

    if ext == "pdf":
        count = pdf_page_count(data)
        image = render_pdf_page(data, pdf_page)
        return LoadedInput(
            image=image, filename=filename, source_format="PDF", file_size_bytes=len(data),
            width=image.width, height=image.height, mode_before_rgb="RGB", is_pdf=True,
            pdf_page=pdf_page + 1, pdf_page_count=count,
            notes=[f"PDF page {pdf_page + 1}/{count} rendered at {settings.PDF_RENDER_DPI} DPI."],
        )

    try:
        with Image.open(io.BytesIO(data)) as probe:
            probe.verify()  # structural check
        img = Image.open(io.BytesIO(data))
        img.load()  # full decode -- catches truncated files
    except Image.DecompressionBombError as exc:
        raise InputError("The image is too large to process safely.") from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise InputError(f"The image could not be decoded (corrupted or not a real image): {exc}") from exc

    fmt = (img.format or ext.upper()).upper()
    if fmt not in {"PNG", "JPEG", "MPO", "WEBP", "TIFF"}:
        raise InputError(f"Decoded format '{fmt}' is not supported.")

    notes = []
    if getattr(img, "n_frames", 1) > 1:
        notes.append(f"Multi-frame file: only frame 1 of {img.n_frames} is analysed.")
        img.seek(0)
    mode = img.mode
    if mode in ("RGBA", "LA", "PA") or (mode == "P" and "transparency" in img.info):
        notes.append("Transparency was discarded by RGB conversion (same as training: .convert('RGB')).")
    if mode in ("I;16", "I", "F"):
        # 16-bit / float images: scale to 8-bit before RGB conversion
        arr = np.asarray(img).astype(np.float64)
        arr = (255 * (arr - arr.min()) / max(arr.max() - arr.min(), 1e-9)).astype(np.uint8)
        img = Image.fromarray(arr)
        notes.append("High bit-depth image was rescaled to 8-bit.")

    rgb = img.convert("RGB")
    if min(rgb.size) < 32:
        raise InputError("The image is too small (minimum 32 px per side).")

    return LoadedInput(
        image=rgb, filename=filename, source_format=fmt, file_size_bytes=len(data),
        width=rgb.width, height=rgb.height, mode_before_rgb=mode, notes=notes,
    )


def downscale_for_display(image: Image.Image, max_side: int = settings.MAX_DISPLAY_SIDE) -> Image.Image:
    if max(image.size) <= max_side:
        return image
    scale = max_side / max(image.size)
    return image.resize((round(image.width * scale), round(image.height * scale)), Image.LANCZOS)
