import streamlit as st

from config import settings
from config.model_config import CASIA, get_doctamper_config
from services.metrics import casia_metrics, doctamper_metrics
from ui.components import banner, footer, page_header, pipeline_diagram, section
from ui.state import init_state

init_state()

page_header("📘", "About & Methodology", "Objective, data, architectures, evaluation, limitations and disclaimer.")
cfg = get_doctamper_config()
cm = casia_metrics()
t = doctamper_metrics().get("held_out_test_metrics", {})

section("Project objective")
st.markdown(
    f"""**{settings.APP_NAME}** studies two complementary questions about a possibly manipulated image:
1. *Has this image been manipulated?* An image-level authenticity classifier (CASIA Dual-Stream CNN).
2. *Where might it have been manipulated?* A pixel-level localization model (DocTamper ResNet34 U-Net).

The application runs both trained checkpoints on real inputs, shows their raw outputs side by side, and makes
the uncertainty and the limits of each model explicit."""
)

section("Supplementary model · CASIA Dual-Stream CNN (natural-photo authenticity score)")
st.markdown(
    f"""- **Data:** CASIA v1.0 and v2.0 image-tampering datasets (natural photographs with splicing / copy-move edits).
  Exact duplicates were removed by SHA-256, then a stratified 70/15/15 split was made (seed 42): 9,348 train /
  2,003 validation / 2,004 test images.
- **Inputs:** two 224×224 RGB tensors in [0, 1] (no mean/std normalisation). The **RGB** stream is the resized image.
  The **ELA** stream re-saves the full-resolution image as JPEG (quality {CASIA.ela_quality}), takes the absolute
  difference and scales it so the maximum difference becomes 255, then resizes.
- **Architecture:** two identical 4-block CNN feature extractors (Conv3×3 → BN → ReLU → MaxPool; 32/64/128/256
  channels; global average pooling) → concatenation (512) → Linear 256 + BN + ReLU + Dropout 0.4 → Linear 128 +
  ReLU + Dropout 0.3 → Linear 2. 943,746 parameters.
- **Training:** cross-entropy, AdamW (lr 5e-4, wd 1e-4), ReduceLROnPlateau, early stopping on validation F1.
  Best checkpoint: epoch {cm.get('best_epoch')} (validation F1 {cm.get('best_validation_f1', 0):.4f}).
- **Output:** softmax over (Authentic, Tampered). These are **model scores, not calibrated probabilities**."""
)

section("Primary model · DocTamper ResNet34 U-Net (V1 baseline)")
st.markdown(
    f"""- **Data:** the DocTamper dataset (LMDB) of document images with pixel-level tampering masks. Training used
  5,000 images and validation 500, from a seeded, index-disjoint 90/10 split of the TrainingSet. The separate
  TestingSet ({t.get('test_samples', 0):,} images) was used once for final evaluation.
- **Inputs:** 512×512 RGB, scaled to [0, 1], ImageNet normalisation (mean 0.485/0.456/0.406, std 0.229/0.224/0.225).
- **Architecture:** ResNet34 encoder (ImageNet initialisation) with skip connections to four decoder blocks
  (bilinear upsampling + double 3×3 conv), a final 64→32 conv, and a 1×1 conv producing one logit per pixel.
  24,512,417 parameters.
- **Training:** 0.5·weighted BCE (positive-pixel weight {doctamper_metrics().get('positive_pixel_weight', 0):.1f}) +
  0.5·soft Dice; AdamW (lr 1e-4); paired flips/rotations; mixed precision; 8 epochs.
- **Inference:** logits → sigmoid (once) → probability map → threshold **{cfg.threshold:.2f}**, chosen on the
  validation set only → binary mask. Altered Area Ratio = positive mask pixels / total pixels × 100."""
)

section("DocTamper V2 (improved model and document verdict)")
st.markdown(
    """V2 fixes the measured weaknesses of V1 and is trained with `kaggle/DocTamperAI_V2_Training.ipynb`:
- **Fine-tuned from V1** on the full DocTamper training pool under a fixed GPU time budget, with a
  2,000-image validation set that neither V1 nor V2 trained on.
- **JPEG recompression channels:** the input is RGB plus the error after re-saving at JPEG quality 75 and 95.
  Edited regions respond differently to re-compression, a trace that plain RGB hides.
- **Lower positive-pixel weight (≤10 instead of 57.7)** to reduce false-positive pixels, and random JPEG re-saving
  as augmentation instead of horizontal flips.
- **Patch verdict head:** a small classifier on the deepest encoder features learns *clean vs tampered*
  256×256 patches. Clean patches come from untouched regions of the same DocTamper documents, so authentic and
  tampered examples share one source (avoiding CASIA's format shortcut). A page is **Suspicious** if any
  JPEG-grid-aligned tile reaches the threshold chosen on validation (Youden J).
- Pixel and verdict thresholds are chosen on validation; the test set is used once."""
)
st.caption(f"Active localization model: {cfg.name} ({cfg.version.upper()}).")

section("Workflow")
pipeline_diagram()

section("Evaluation metrics")
st.markdown(
    """- **Accuracy, precision, recall, F1** (Tampered = positive class) and **ROC-AUC** for the classifier.
- **Dice** = 2|P∩G| / (|P|+|G|) and **IoU** = |P∩G| / |P∪G|, averaged per image, for localization.
- **Pixel precision / recall** are pooled over all test pixels (TP, FP, FN counts).
- Validation data was used for checkpoint selection and threshold choice; test data was used once. In the app,
  validation results and test results are always labelled separately."""
)

section("Limitations")
st.markdown(
    f"""- **Verdict scope:** the V2 verdict is calibrated on DocTamper-style document patches. It can miss edits unlike
  DocTamper's (e.g. AI inpainting, print-and-scan) and, because a page has many tiles, the page-level false-alarm
  rate is higher than the per-tile rate. No model guarantees correct predictions.
- **Domain mismatch (CASIA):** the classifier was trained on natural photographs, not documents. Its scores on
  document images are outside the validated domain. In a synthetic smoke test it scored both an authentic and a
  tampered invoice as Tampered.
- **Format confound (CASIA):** every TIFF image in the CASIA splits is Tampered, so lossless inputs (PNG, rendered
  PDF pages, screenshots, illustrations) may be pushed towards "Tampered" by compression traces rather than by edits.
  This is a likely cause of the earlier "cartoon → Tampered 100%" observation.
- **Modest localization accuracy (DocTamper V1):** test Dice {t.get('test_dice', 0) * 100:.2f}%, IoU
  {t.get('test_iou', 0) * 100:.2f}%, pixel precision {t.get('pixel_precision', 0) * 100:.2f}%. Expect false-positive
  regions; V1 is a pilot (5,000 images, 8 epochs).
- **Resolution:** resize mode squeezes whole pages into 512×512, which can hide small edits; tiled mode analyses
  native-resolution windows but is slower.
- **Domain screening is heuristic:** no trained document classifier is included. The screening combines image
  statistics with the user's declaration and has not been validated on a labelled dataset.
- **No calibration:** neither model's outputs are calibrated probabilities."""
)

section("Ethical and forensic disclaimer")
banner(settings.FORENSIC_DISCLAIMER, "warn")
st.markdown(
    """- Do not use these outputs as the sole basis for accusing anyone of fraud or for any legal, employment,
  financial or administrative decision.
- Uploaded files are processed in memory for the current session. They are not stored unless you enable report
  saving in the sidebar. If the app is exposed through a public tunnel, anyone with the link can use it."""
)
footer()
