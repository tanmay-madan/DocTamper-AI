"""
Document-input screening.

IMPORTANT -- WHAT THIS IS AND IS NOT
------------------------------------
This is NOT a trained document classifier and it does not "recognise" documents.
It measures a few interpretable image properties that documents usually have
(light, low-colour background; many small dark strokes arranged in horizontal
text lines) and combines them with the user's own declaration of the input type.

It has NOT been validated on a labelled dataset; it was only sanity-checked on a
handful of synthetic samples (tests/test_preprocessing.py). It can be fooled in
both directions (e.g. a screenshot of text passes; a dark, colourful brochure fails).
Its only purpose is to decide whether to show the out-of-domain warning and to
avoid presenting a definitive Authentic/Tampered verdict for inputs that are
clearly not documents.

A proper replacement would be a classifier trained on e.g. RVL-CDIP (documents)
vs. natural/illustration images, validated on a held-out labelled set.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image

from config import settings

DECLARATIONS = {
    "scanned": "Scanned document",
    "photographed": "Photograph of a document",
    "pdf": "PDF-rendered page",
    "photo": "Ordinary photograph (not a document)",
    "illustration": "Illustration / graphic / screenshot",
    "unknown": "Not sure",
}
DOCUMENT_DECLARATIONS = {"scanned", "photographed", "pdf"}

STATUS_LABELS = {
    "in_domain": "Consistent with document domain",
    "uncertain": "Uncertain - possibly outside document domain",
    "out_of_domain": "Likely outside document domain",
}


@dataclass
class ValidationResult:
    status: str                     # in_domain | uncertain | out_of_domain
    heuristic_status: str
    declaration: str
    features: dict
    reasons: list[str] = field(default_factory=list)
    reliable_for_documents: bool = False

    @property
    def label(self) -> str:
        return STATUS_LABELS[self.status]

    @property
    def warning(self) -> str | None:
        return None if self.status == "in_domain" else settings.DOMAIN_WARNING

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "status_label": self.label,
            "heuristic_status": self.heuristic_status,
            "user_declaration": DECLARATIONS.get(self.declaration, self.declaration),
            "features": self.features,
            "reasons": self.reasons,
            "method": "Interpretable image heuristics + user declaration (not a trained classifier; not validated)",
        }


def _colorfulness(rgb: np.ndarray) -> float:
    """Hasler & Suesstrunk (2003) colourfulness metric."""
    r, g, b = [rgb[..., i].astype(np.float32) for i in range(3)]
    rg, yb = r - g, 0.5 * (r + g) - b
    return float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))


def compute_features(image: Image.Image, work_side: int = 1200) -> dict:
    rgb = np.asarray(image.convert("RGB"))
    h, w = rgb.shape[:2]
    scale = work_side / max(h, w)
    if scale < 1:
        rgb = cv2.resize(rgb, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    # 1) Light, low-saturation background (paper). Local background via large median filter
    #    makes this tolerant to uneven lighting in phone photos.
    k = max(15, (min(h, w) // 25) | 1)
    background = cv2.medianBlur(gray, min(k, 255) if min(k, 255) % 2 else min(k, 255) - 1)
    paper = (background > 150) & (hsv[..., 1] < 60)
    paper_ratio = float(paper.mean())

    # 2) Dark thin strokes relative to the local background (black-hat transform).
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    _, strokes = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    strokes = cv2.morphologyEx(strokes, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    stroke_ratio = float((strokes > 0).mean())

    # 3) Text-like connected components (glyph-sized) and their alignment in rows.
    n, _, stats, cents = cv2.connectedComponentsWithStats(strokes, connectivity=8)
    comps = stats[1:]
    cy = cents[1:, 1] if n > 1 else np.array([])
    ch_min, ch_max = max(3, h * 0.003), h * 0.06
    glyph = (comps[:, cv2.CC_STAT_HEIGHT] >= ch_min) & (comps[:, cv2.CC_STAT_HEIGHT] <= ch_max) & \
            (comps[:, cv2.CC_STAT_WIDTH] <= w * 0.15) & (comps[:, cv2.CC_STAT_AREA] >= 4) if len(comps) else np.array([], bool)
    gy = cy[glyph] if len(comps) else np.array([])
    gh = comps[glyph, cv2.CC_STAT_HEIGHT] if len(comps) else np.array([])
    glyph_count = int(glyph.sum()) if len(comps) else 0

    aligned = 0
    if glyph_count:
        order = np.argsort(gy)
        ys, hs = gy[order], gh[order]
        for i in range(len(ys)):
            tol = max(2.0, 0.35 * hs[i])
            lo, hi = np.searchsorted(ys, ys[i] - tol), np.searchsorted(ys, ys[i] + tol)
            if hi - lo - 1 >= 3:  # at least 3 neighbours on the same row
                aligned += 1
    aligned_ratio = aligned / glyph_count if glyph_count else 0.0

    # 4) Row structure: horizontal projection profile of strokes alternates text/gap.
    profile = (strokes > 0).mean(axis=1)
    active = profile > max(0.002, profile.mean() * 0.3)
    transitions = int(np.count_nonzero(active[1:] != active[:-1]))

    return {
        "analysed_size": f"{w}x{h}",
        "paper_background_ratio": round(paper_ratio, 3),
        "colorfulness": round(_colorfulness(rgb), 1),
        "stroke_pixel_ratio": round(stroke_ratio, 4),
        "glyph_components": glyph_count,
        "glyph_density_per_megapixel": round(glyph_count / (h * w / 1e6), 1),
        "row_aligned_glyph_ratio": round(aligned_ratio, 3),
        "text_row_transitions": transitions,
    }


def heuristic_status(f: dict) -> tuple[str, list[str]]:
    reasons, points = [], 0
    if f["paper_background_ratio"] >= 0.45:
        points += 1; reasons.append(f"Light low-saturation background covers {f['paper_background_ratio']:.0%} of the image.")
    else:
        reasons.append(f"Only {f['paper_background_ratio']:.0%} of the image looks like a light paper background.")
    if f["colorfulness"] <= 35:
        points += 1; reasons.append(f"Low colourfulness ({f['colorfulness']}), typical of documents.")
    else:
        reasons.append(f"High colourfulness ({f['colorfulness']}), atypical for documents.")
    if f["stroke_pixel_ratio"] > 0.12:
        reasons.append(f"Dark-stroke pixels cover {f['stroke_pixel_ratio']:.0%} of the image: "
                       "dense texture rather than text on paper.")
    elif f["glyph_components"] >= 80 and f["row_aligned_glyph_ratio"] >= 0.5:
        points += 2; reasons.append(
            f"{f['glyph_components']} glyph-sized strokes, {f['row_aligned_glyph_ratio']:.0%} aligned in horizontal rows.")
    elif f["glyph_components"] >= 25 and f["row_aligned_glyph_ratio"] >= 0.35:
        points += 1; reasons.append(f"Some text-like structure ({f['glyph_components']} glyph-sized strokes).")
    else:
        reasons.append("Little or no text-line structure detected.")
    if f["text_row_transitions"] >= 16:
        points += 1; reasons.append(f"Projection profile shows {f['text_row_transitions'] // 2} text-row bands.")

    if points >= 4:
        return "in_domain", reasons
    if points <= 1 or f["glyph_components"] < 15:
        return "out_of_domain", reasons
    return "uncertain", reasons


def validate_document(image: Image.Image, declaration: str = "unknown") -> ValidationResult:
    feats = compute_features(image)
    h_status, reasons = heuristic_status(feats)

    if declaration in DOCUMENT_DECLARATIONS:
        status = h_status
        small_crop = max(image.size) <= 1024
        doc_like = (feats["colorfulness"] <= 35 and feats["stroke_pixel_ratio"] <= 0.12
                    and feats["paper_background_ratio"] >= 0.3)
        if h_status != "in_domain" and small_crop and doc_like:
            # Close-up crops (e.g. DocTamper's 512x512 samples) have few, large characters, so the
            # full-page text-line rules are unreliable; colour and texture still look like paper.
            status = "in_domain"
            reasons.append("Small document crop: text-line statistics are unreliable at this size, so the "
                           "user's declaration is accepted because colour and texture are document-like.")
        elif h_status != "in_domain":
            reasons.append("User declared a document, but the image properties do not clearly support it.")
    elif declaration in ("photo", "illustration"):
        status = "out_of_domain"
        reasons.append(f"User declared the input as: {DECLARATIONS[declaration]}.")
    else:  # unknown
        status = "uncertain" if h_status == "in_domain" else h_status
        reasons.append("Input type was not declared, so it cannot be confirmed as a document.")

    return ValidationResult(
        status=status, heuristic_status=h_status, declaration=declaration,
        features=feats, reasons=reasons, reliable_for_documents=(status == "in_domain"),
    )
