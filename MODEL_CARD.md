# Model card: DocTamper V2

**Task:** pixel-level localization of edited regions in document images, plus a patch-level tampered/clean verdict.
**Architecture:** ResNet-34 U-Net, 5 input channels (RGB + JPEG recompression-error maps, q75 and q95), 1x1 conv mask
output, verdict head (average + max pooling, Linear 1024-256-1). Initialised from the V1 weights.
**Supporting model:** CASIA dual-stream CNN (RGB + ELA), about 944k parameters, image-level only.

## Training data
DocTamper training pool (V1 used 5,000 train / 500 validation images). 256 x 256 patches; clean = 0 tampered pixels,
tampered = at least 0.2%, others ignored. About half of the patches are centred on tampered pixels. JPEG re-save
augmentation (quality 70 to 100, p = 0.5).

## Training setup
AdamW (lr 2e-4, weight decay 1e-4), cosine schedule with 300 warm-up steps, fp16, batch 16, one Kaggle T4 for about
110 minutes. Loss: BCE (pos_weight capped at 10) + soft Dice + 0.5 x verdict BCE. Checkpoint chosen by the mean of
validation Dice and verdict AUC.

## Evaluation (deployed model, thresholds fixed on validation)
Training pool: 118,000 DocTamper images; 44,593 steps (713,488 patches, 110 minutes on a T4); 24,781,346 parameters.

| Pixel metrics | Dice | IoU | Precision | Recall |
|---|---|---|---|---|
| Validation (2,000) | 0.916 | 0.863 | 0.925 | 0.933 |
| **Test (30,000)** | **0.911** | **0.856** | 0.910 | 0.937 |
| FCD (2,000) | 0.881 | 0.810 | 0.868 | 0.953 |
| SCD (3,000) | 0.884 | 0.807 | 0.848 | 0.967 |

| Verdict (patches) | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| Validation (7,830) | 98.9% | 98.4% | 99.2% | 98.8% | 0.9987 |
| **Test (117,220)** | **98.4%** | 98.5% | 97.8% | 98.1% | 0.9983 |
| FCD (7,931) | 89.9% | 85.0% | 100% | 91.9% | 0.9999 |
| SCD (11,642) | 99.0% | 98.2% | 99.6% | 98.9% | 0.9953 |

Pixel threshold 0.90, verdict threshold 0.6845. Test confusion matrix: 66,190 clean correct, 748 false alarms, 49,155
tampered found, 1,127 missed. On FCD the verdict makes no misses but 799 false alarms, so the verdict threshold is less
well calibrated for that tampering type. V1 baseline on the same validation images: Dice 0.344, precision 0.224.

## Intended use
Research, education and decision support: showing a reviewer where to look.

## Out-of-scope / known failures
- Not legal or forensic proof.
- Not validated on real forgeries, phone photos, print-and-scan copies or AI-generated edits.
- Born-digital PDFs and lossless images can produce false alarms (the app shows a low-confidence warning).
- A page has many tiles, so the chance of at least one false alarm per page is higher than the per-tile rate.
