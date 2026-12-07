"""End-to-end analysis: validation -> CASIA classification -> DocTamper localization."""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
from PIL import Image

from config import settings
from services.classification import CasiaClassifier, ClassificationResult
from services.document_validation import ValidationResult, validate_document
from services.localization import DocTamperLocalizer, PatchVerdict, probability_statistics
from services.postprocessing import PostProcessConfig, component_count, connected_components, postprocess_mask
from services.preprocessing import LoadedInput, downscale_for_display


@dataclass
class AnalysisRecord:
    report_id: str
    timestamp: datetime
    input_info: dict
    input_notes: list[str]
    validation: ValidationResult
    classification: ClassificationResult
    probability_map: np.ndarray          # float16, aligned with `work_image`
    work_image: Image.Image              # image at the resolution of the probability map
    display_image: Image.Image           # downscaled copy for UI / reports
    threshold: float                     # model default threshold (validation-selected)
    localization_mode: str
    localization_tiles: int
    logit_range: tuple[float, float]
    timings_ms: dict
    model_info: dict
    patch_verdict: PatchVerdict | None = None   # V2 document-level evidence (None for V1)
    observations: list[str] = field(default_factory=list)

    # ---- derived (computed from the stored probability map; no re-inference) ----
    @property
    def prob(self) -> np.ndarray:
        return self.probability_map.astype(np.float32)

    def raw_mask(self, threshold: float | None = None) -> np.ndarray:
        return (self.prob >= (self.threshold if threshold is None else threshold)).astype(np.uint8)

    def stats(self, threshold: float | None = None) -> dict:
        return probability_statistics(self.prob, self.threshold if threshold is None else threshold)

    def processed_mask(self, threshold: float | None, pp: PostProcessConfig) -> np.ndarray:
        return postprocess_mask(self.raw_mask(threshold), pp)

    @property
    def verdict(self) -> str:
        """Headline label (DocTamper). Never definitive outside the validated domain."""
        if self.validation.status != "in_domain":
            return "Unvalidated input"
        if self.patch_verdict is None:
            return "No calibrated verdict (V1)"
        return self.patch_verdict.label

    @property
    def caution(self) -> str | None:
        """Low-confidence note for inputs that differ from the training data (no JPEG history).

        DocTamper V2 reads JPEG recompression traces and was trained on JPEG-compressed scans.
        Born-digital files (PDF renders, lossless PNG/TIFF) carry no such history, so a
        Suspicious result on them is more likely to be a false alarm. The verdict itself is
        never changed; this only tells the reader how much weight to give it.
        """
        if self.patch_verdict is None or self.model_info["doctamper"].get("input_channels") != 5:
            return None
        if self.input_info.get("compression") == "lossy (JPEG)":
            return None
        if not self.patch_verdict.suspicious:
            return None
        return ("Low confidence: this file has no JPEG compression history (born-digital PDF render or lossless "
                "image). V2 was trained on JPEG-compressed scans, so a Suspicious result here may be a false alarm. "
                "Verify with the original scan or photo if possible.")

    @property
    def verdict_kind(self) -> str:
        if self.validation.status != "in_domain":
            return "unvalidated"
        if self.patch_verdict is None:
            return "neutral"
        return "tampered" if self.patch_verdict.suspicious else "authentic"

    def history_row(self) -> dict:
        s = self.stats()
        return {
            "report_id": self.report_id,
            "timestamp": self.timestamp.strftime("%Y-%m-%d %H:%M:%S UTC"),
            "filename": self.input_info["filename"],
            "domain_status": self.validation.status,
            "doc_verdict": self.verdict,
            "verdict_score": self.patch_verdict.score if self.patch_verdict else None,
            "casia_class": self.classification.predicted_class,
            "casia_score": self.classification.top_score,
            "tampered_score": self.classification.scores["Tampered"],
            "altered_area_percent": s["altered_area_percent"],
            "max_probability": s["max_probability"],
            "localization_mode": self.localization_mode,
            "total_ms": self.timings_ms["total"],
        }

    def to_json_dict(self, threshold: float | None = None, pp: PostProcessConfig | None = None) -> dict:
        t = self.threshold if threshold is None else threshold
        raw = self.raw_mask(t)
        d = {
            "report_id": self.report_id,
            "generated_by": f"{settings.APP_NAME} {settings.APP_VERSION}",
            "analysis_timestamp_utc": self.timestamp.isoformat(),
            "input": self.input_info,
            "input_notes": self.input_notes,
            "document_validation": self.validation.to_dict(),
            "headline": self.verdict,
            "caution": self.caution,
            "document_verdict": (self.patch_verdict.to_dict() if self.patch_verdict else
                                 {"available": False, "reason": "DocTamper V1 has no calibrated verdict head"}),
            "classification": {
                "model": self.model_info["casia"]["name"],
                "role": "supplementary (natural-photo model, not validated on documents)",
                **self.classification.to_dict(),
                "note": "Softmax scores are model outputs, not calibrated probabilities of authenticity or forgery.",
            },
            "localization": {
                "model": self.model_info["doctamper"]["name"],
                "version": self.model_info["doctamper"]["version"],
                "mode": self.localization_mode,
                "tiles": self.localization_tiles,
                "probability_map_resolution": f"{self.work_image.width}x{self.work_image.height}",
                "logit_range": [round(x, 4) for x in self.logit_range],
                "model_default_threshold": self.threshold,
                "threshold_used": t,
                "raw_mask_statistics": probability_statistics(self.prob, t),
                "raw_mask_components": component_count(raw),
                "top_regions_raw": connected_components(raw, self.prob, top=10),
            },
            "timings_ms": {k: round(v, 1) for k, v in self.timings_ms.items()},
            "models": self.model_info,
            "technical_observations": self.observations,
            "disclaimer": settings.FORENSIC_DISCLAIMER,
        }
        if pp is not None and pp.enabled:
            post = postprocess_mask(raw, pp)
            d["localization"]["post_processing"] = {
                "config": pp.to_dict(),
                "altered_area_percent": 100 * post.sum() / post.size,
                "components": component_count(post),
                "note": "Post-processed mask is derived from the raw mask; the raw prediction is unchanged.",
            }
        return d


def _observations(rec: AnalysisRecord) -> list[str]:
    obs = []
    c, v, s = rec.classification, rec.validation, rec.stats()
    obs.append(f"Document screening: {v.label} (user declaration: {v.to_dict()['user_declaration']}).")
    if v.status != "in_domain":
        obs.append(settings.DOMAIN_WARNING)
    pv = rec.patch_verdict
    if pv is not None:
        obs.append(
            f"DocTamper {rec.model_info['doctamper']['version'].upper()} verdict: {pv.label}. Highest tile score "
            f"{pv.score:.3f} vs validation-selected threshold {pv.threshold:.3f}; {pv.flagged} of "
            f"{pv.tile_probs.size} tiles ({pv.tile_size}px) flagged."
        )
        if len(pv.tile_probs.ravel()) > 4:
            obs.append("The verdict threshold was calibrated per 256px tile; a page has many tiles, so the chance "
                       "of at least one false alarm per page is higher than the per-tile false-positive rate.")
    else:
        obs.append("No calibrated document verdict: DocTamper V1 has no verdict head (install V2).")
    obs.append(
        f"Supplementary CASIA output: {c.predicted_class} (softmax {c.top_score:.3f}, margin {c.margin:.3f}). "
        "CASIA was trained on natural photographs (CASIA v1/v2), not documents; on document images this "
        "score is outside the model's validated domain."
    )
    if rec.input_info["compression"] != "lossy (JPEG)":
        obs.append(
            f"Input is {rec.input_info['compression']}. In the CASIA training data every TIFF (lossless) image "
            "was labelled Tampered, so ELA-based scores on non-JPEG inputs may reflect compression format "
            "rather than manipulation."
        )
    obs.append(
        f"DocTamper localization ({rec.localization_mode} mode): {s['altered_area_percent']:.2f}% of pixels "
        f"at or above threshold {s['threshold']:.2f}; max pixel probability {s['max_probability']:.3f}, "
        f"mean {s['mean_probability']:.3f}."
    )
    regions = connected_components(rec.raw_mask(), rec.prob, top=3)
    if regions:
        r = regions[0]
        obs.append(
            f"{component_count(rec.raw_mask())} connected region(s) in the raw mask; largest covers "
            f"{r['area_percent']:.2f}% at x={r['x']}, y={r['y']} ({r['width']}x{r['height']} px)."
        )
    else:
        obs.append("No pixel reached the localization threshold.")
    if s["altered_area_percent"] > 25:
        obs.append("A large flagged area usually indicates a false-positive pattern (e.g. out-of-domain input) "
                   "rather than genuine tampering; inspect the heatmap.")
    if rec.caution:
        obs.append(rec.caution)
    if rec.localization_mode == "resize" and max(rec.work_image.size) > 1024:
        obs.append("Large page analysed in resize mode (downscaled to 512x512); small edits can be missed. "
                   "Tiled mode analyses at native resolution.")
    if rec.model_info["doctamper"]["version"] == "v1":
        obs.append("V1 localization test performance is modest (see Model Performance); masks are indicative only.")
    else:
        obs.append("Localization masks are model evidence for where to look, not proof; see Model Performance for "
                   "measured test accuracy.")
    if rec.model_info["doctamper"].get("input_channels") == 5 and rec.localization_mode == "resize":
        obs.append("V2 reads JPEG compression traces; resize mode destroys them. Use tiled mode for V2 results.")
    return obs


def analyze(loaded: LoadedInput, classifier: CasiaClassifier, localizer: DocTamperLocalizer,
            declaration: str = "unknown", mode: str = "resize") -> AnalysisRecord:
    t0 = time.perf_counter()
    validation = validate_document(loaded.image, declaration)
    t1 = time.perf_counter()
    cls = classifier.predict(loaded.image)  # full resolution, as in training (ELA before resize)
    t2 = time.perf_counter()

    work = loaded.image
    notes = list(loaded.notes)
    if max(work.size) > settings.TILED_MAX_SIDE:
        work = downscale_for_display(work, settings.TILED_MAX_SIDE)
        notes.append(f"Localization map computed at {work.width}x{work.height} (image downscaled from "
                     f"{loaded.width}x{loaded.height}).")
    loc = localizer.predict(work, mode=mode)
    pv = localizer.patch_verdict(work)
    t3 = time.perf_counter()

    rec = AnalysisRecord(
        report_id=f"DTA-{datetime.now(timezone.utc):%Y%m%d}-{uuid.uuid4().hex[:8].upper()}",
        timestamp=datetime.now(timezone.utc),
        input_info=loaded.info(),
        input_notes=notes,
        validation=validation,
        classification=cls,
        probability_map=loc.probability_map.astype(np.float16),
        work_image=work,
        display_image=downscale_for_display(loaded.image),
        threshold=loc.threshold,
        localization_mode=mode,
        localization_tiles=loc.tiles,
        logit_range=loc.logit_range,
        timings_ms={
            "validation": (t1 - t0) * 1000,
            "classification": (t2 - t1) * 1000,
            "localization": (t3 - t2) * 1000 - (pv.inference_ms if pv else 0),
            "verdict": pv.inference_ms if pv else 0.0,
            "total": (t3 - t0) * 1000,
        },
        model_info={"casia": classifier.info(), "doctamper": localizer.info()},
        patch_verdict=pv,
    )
    rec.observations = _observations(rec)
    return rec
