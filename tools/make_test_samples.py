"""
Generate SYNTHETIC test inputs for smoke/scenario testing (no real documents are bundled).

These are not a benchmark. Synthetic tampering (re-typed text pasted into a JPEG page)
only checks that the pipeline runs end-to-end and that Dice/IoU code works. Real accuracy
must be measured on the DocTamper / CASIA test sets with evaluation/*.py.

Usage:  python tools/make_test_samples.py [output_dir]
"""
from __future__ import annotations

import io
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONT_DIRS = ["/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/truetype/liberation",
             "/usr/share/fonts/truetype/freefont", "/usr/local/share/fonts",
             "C:/Windows/Fonts", "/Library/Fonts"]


def _font(size: int, bold: bool = False, alt: bool = False) -> ImageFont.ImageFont:
    names = (["LiberationSerif-Regular.ttf", "DejaVuSerif.ttf", "times.ttf"] if alt else
             ["DejaVuSans-Bold.ttf", "arialbd.ttf"] if bold else
             ["DejaVuSans.ttf", "LiberationSans-Regular.ttf", "arial.ttf"])
    for d in FONT_DIRS:
        for n in names:
            p = Path(d) / n
            if p.exists():
                return ImageFont.truetype(str(p), size)
    try:  # Pillow >= 10.1: scalable built-in font (keeps text size correct when no TTF is installed)
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def jpeg_roundtrip(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def make_document(width=1240, height=1754, seed=0) -> tuple[Image.Image, list]:
    """A4-like invoice page at 150 DPI. Returns image and list of (bbox, text) amount fields."""
    rng = random.Random(seed)
    img = Image.new("RGB", (width, height), (250, 250, 247))
    d = ImageDraw.Draw(img)
    d.text((90, 80), "ACME LOGISTICS PVT LTD", font=_font(44, bold=True), fill=(20, 30, 60))
    d.text((90, 140), "12 Industrial Estate, Sector 5, New City 110001", font=_font(22), fill=(60, 60, 60))
    d.text((width - 420, 80), "TAX INVOICE", font=_font(40, bold=True), fill=(20, 30, 60))
    d.line((90, 200, width - 90, 200), fill=(40, 40, 40), width=3)
    body = _font(24)
    y = 240
    for label, value in [("Invoice No:", "INV-2026-04817"), ("Date:", "14 March 2026"),
                         ("Customer:", "Northwind Traders"), ("GSTIN:", "07AABCN1234F1Z5")]:
        d.text((90, y), label, font=body, fill=(30, 30, 30))
        d.text((300, y), value, font=body, fill=(30, 30, 30))
        y += 40
    y += 30
    d.rectangle((90, y, width - 90, y + 44), fill=(225, 230, 240))
    for x, h in [(100, "Item"), (620, "Qty"), (760, "Rate"), (960, "Amount")]:
        d.text((x, y + 8), h, font=_font(24, bold=True), fill=(20, 20, 20))
    y += 60
    fields = []
    items = ["Freight charges Delhi-Mumbai", "Handling & loading", "Warehouse storage (May)",
             "Insurance premium", "Documentation fee", "Fuel surcharge", "Packaging material"]
    for item in items:
        qty, rate = rng.randint(1, 9), rng.randint(150, 4800)
        amount = f"{qty * rate:,}.00"
        d.text((100, y), item, font=body, fill=(30, 30, 30))
        d.text((620, y), str(qty), font=body, fill=(30, 30, 30))
        d.text((760, y), f"{rate:,}.00", font=body, fill=(30, 30, 30))
        d.text((960, y), amount, font=body, fill=(30, 30, 30))
        bbox = d.textbbox((960, y), amount, font=body)
        fields.append((bbox, amount))
        y += 46
        d.line((90, y - 6, width - 90, y - 6), fill=(210, 210, 210), width=1)
    y += 20
    d.text((760, y), "TOTAL", font=_font(28, bold=True), fill=(10, 10, 10))
    d.text((960, y), "48,250.00", font=_font(28, bold=True), fill=(10, 10, 10))
    fields.append((d.textbbox((960, y), "48,250.00", font=_font(28, bold=True)), "TOTAL"))
    y += 90
    para = ("Payment is due within 30 days of the invoice date. Late payments attract interest at "
            "1.5% per month. All disputes are subject to New City jurisdiction only. Goods once "
            "dispatched will not be taken back. This is a computer generated invoice.")
    words, line = para.split(), ""
    for w in words:
        if d.textlength(line + " " + w, font=_font(22)) > width - 180:
            d.text((90, y), line.strip(), font=_font(22), fill=(50, 50, 50))
            y += 34
            line = ""
        line += " " + w
    d.text((90, y), line.strip(), font=_font(22), fill=(50, 50, 50))
    d.text((width - 420, height - 220), "Authorised Signatory", font=_font(24), fill=(30, 30, 30))
    d.line((width - 420, height - 240, width - 120, height - 240), fill=(30, 30, 30), width=2)
    # mild scanner noise
    arr = np.asarray(img).astype(np.float32)
    arr += np.random.default_rng(seed).normal(0, 2.0, arr.shape)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.4))
    return img, fields


def tamper(doc: Image.Image, fields: list, which: list[int], new_texts: list[str]) -> tuple[Image.Image, np.ndarray]:
    """Cover amount fields with a background patch and re-type new values in a different font."""
    img = doc.copy()
    d = ImageDraw.Draw(img)
    mask = np.zeros((img.height, img.width), np.uint8)
    for idx, text in zip(which, new_texts):
        (x0, y0, x1, y1), _ = fields[idx]
        pad = 4
        box = (x0 - pad, y0 - pad, max(x1, x0 + 200) + pad, y1 + pad)
        d.rectangle(box, fill=(252, 252, 252))
        d.text((x0, y0 - 2), text, font=_font(25, alt=True), fill=(15, 15, 15))
        mask[box[1]:box[3], box[0]:box[2]] = 1
    return img, mask


def make_photo_like(w=1024, h=768, seed=1) -> Image.Image:
    """Smooth natural-scene stand-in: sky gradient, hills, textured ground, blur + noise."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    sky = np.stack([120 + 80 * (1 - yy / h), 160 + 60 * (1 - yy / h), 230 - 20 * (yy / h)], -1)
    img = sky.copy()
    horizon = (h * 0.55 + 60 * np.sin(xx / 90.0) + 30 * np.sin(xx / 37.0)).astype(int)
    ground = yy > horizon
    tex = rng.normal(0, 18, (h, w))
    img[ground] = np.stack([70 + tex, 120 + tex, 50 + tex * 0.5], -1)[ground]
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    for _ in range(25):
        x, y = rng.integers(0, w), rng.integers(int(h * 0.55), h)
        r = rng.integers(10, 40)
        d.ellipse((x - r, y - 2 * r, x + r, y), fill=(int(rng.integers(20, 60)), int(rng.integers(80, 140)), 30))
    im = im.filter(ImageFilter.GaussianBlur(1.2))
    arr = np.asarray(im).astype(np.float32) + rng.normal(0, 4, (h, w, 3))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def make_illustration(w=900, h=900) -> Image.Image:
    """Flat-colour cartoon-style illustration (lossless)."""
    im = Image.new("RGB", (w, h), (255, 214, 102))
    d = ImageDraw.Draw(im)
    d.ellipse((200, 180, 700, 680), fill=(255, 255, 255), outline=(0, 0, 0), width=8)
    d.ellipse((330, 330, 400, 420), fill=(0, 0, 0))
    d.ellipse((500, 330, 570, 420), fill=(0, 0, 0))
    d.arc((330, 420, 570, 580), 20, 160, fill=(220, 40, 60), width=14)
    d.polygon([(450, 60), (520, 180), (380, 180)], fill=(70, 130, 230), outline=(0, 0, 0))
    d.rectangle((60, 740, 840, 840), fill=(90, 200, 120), outline=(0, 0, 0), width=6)
    return im


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    doc, fields = make_document(seed=7)
    authentic = jpeg_roundtrip(doc, 85)
    authentic.save(out / "authentic_document.jpg", quality=85)
    doc.save(out / "authentic_document.png")  # same page, lossless (format-bias test)

    t_img, t_mask = tamper(authentic, fields, [1, 3, 7], ["9,940.00", "17,500.00", "98,250.00"])
    t_img.save(out / "tampered_document.jpg", quality=85)
    Image.fromarray(t_mask * 255).save(out / "tampered_document_gt.png")

    s_img, s_mask = tamper(authentic, fields, [4], ["8,800.00"])
    s_img.save(out / "small_tamper_document.jpg", quality=85)
    Image.fromarray(s_mask * 255).save(out / "small_tamper_document_gt.png")

    make_photo_like().save(out / "ordinary_photo.jpg", quality=90)
    make_illustration().save(out / "illustration.png")
    make_illustration().save(out / "illustration.jpg", quality=90)

    raw = (out / "authentic_document.jpg").read_bytes()
    (out / "corrupted.jpg").write_bytes(raw[: len(raw) // 3])
    Image.new("RGB", (64, 64), (255, 0, 0)).save(out / "unsupported.gif")
    (out / "not_an_image.png").write_bytes(b"this is plain text, not a PNG")

    try:  # two-page PDF (requires PyMuPDF)
        import pymupdf as fitz
        pdf = fitz.open()
        for name in ("tampered_document.jpg", "authentic_document.jpg"):
            page = pdf.new_page(width=595, height=842)
            page.insert_image(page.rect, filename=str(out / name))
        pdf.save(out / "two_page_document.pdf")
    except ImportError:
        pass

    # A4 @ 600 DPI (~34.8 MP): render at 150 DPI and upscale 4x so text size scales like a real high-DPI scan
    small, _ = make_document(seed=3)
    big = small.resize((4960, 7016), Image.LANCZOS)
    big.save(out / "large_document.jpg", quality=85)
    print("Wrote samples to", out)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "tests" / "data")
