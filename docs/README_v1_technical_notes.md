# DocTamper AI

**Intelligent Document Forgery Detection & Pixel-Level Tampering Localization**

An academic Streamlit application that runs two independently trained PyTorch models on uploaded documents:

| | Model 1: CASIA | Model 2: DocTamper |
|---|---|---|
| Task | Image-level Authentic / Tampered classification | Pixel-level tampering localization |
| Architecture | Dual-Stream CNN (RGB branch + ELA branch → fusion MLP) | ResNet34 U-Net |
| Input | 224×224 RGB + 224×224 ELA (JPEG q=90), values in [0,1] | 512×512 RGB, ImageNet normalisation |
| Output | Softmax over (Authentic, Tampered) | Logits → sigmoid → probability map → threshold 0.80 → mask |
| Checkpoint | `casia_dual_stream_best.pth` (epoch 13, 943,746 params) | `doctamper_v1_best.pth` (epoch 8, 24,512,417 params) |
| Test results (recovery files) | Acc 90.32 · P 83.16 · R 98.57 · F1 90.21 · AUC 97.52 (n=2,004) | Dice 34.18 · IoU 26.10 · pixel P 20.18 · pixel R 68.81 (n=30,000, t=0.80) |

**V2 (recommended):** `kaggle/DocTamperAI_V2_Training.ipynb` fine-tunes V1 with JPEG-recompression input channels and a
patch **verdict head** ("Suspicious / No evidence of tampering"). Once its ZIP is installed, the app switches to V2
automatically and DocTamper becomes the main result, with CASIA kept as a supplementary score. See **RUN_GUIDE.md**.

All predictions come from the real checkpoints. All metrics come from the recovery files. The app never invents curves or numbers.

---

## Quick start (local)

```bash
pip install -r requirements.txt
python tools/setup_checkpoints.py --casia-zip DocTamperAI_Recovery-CASIA.zip \
                                  --doctamper-zip DocTamperAI_Segmentation_Recovery.zip
streamlit run app.py
```

Kaggle (GPU T4): open `kaggle/DocTamperAI_Kaggle_Runner.ipynb` and follow the cells. They cover dependencies, checkpoint placement, verification, tests, launch, and tunnel access with its security notes.

## Project structure

```
DocTamper-AI/
├── app.py                         # entry point: navigation, sidebar, model status
├── config/
│   ├── settings.py                # paths, limits, theme, disclaimer text (env-overridable)
│   ├── model_config.py            # per-model config; DocTamper version registry (V1 -> V2)
│   └── metrics/                   # verified metrics, training history, splits (from recovery ZIPs)
├── models/
│   ├── casia_model.py             # exact DualStreamCNN from the CASIA notebook
│   ├── doctamper_model.py         # exact ResNet34UNet + architecture registry
│   ├── checkpoint_utils.py        # weights_only loading, strict compatibility report
│   └── checkpoints/               # *.pth (not in git)
├── services/
│   ├── preprocessing.py           # upload validation, PDF rendering, RGB conversion
│   ├── ela_processing.py          # training-identical ELA
│   ├── classification.py          # CASIA inference
│   ├── localization.py            # U-Net inference (resize / tiled), statistics
│   ├── postprocessing.py          # optional morphology / min-area / components
│   ├── document_validation.py     # domain screening (heuristics + user declaration)
│   ├── visualization.py           # mask / heatmap / overlay + Plotly figures
│   ├── metrics.py                 # verified metrics loaders, Dice/IoU, session stats
│   ├── pipeline.py                # end-to-end analysis record
│   ├── report_generator.py        # ReportLab PDF, PNG and JSON exports
│   └── device.py
├── ui/                            # Streamlit components, state, shared result views
├── app_pages/                     # 6 pages (Overview ... About); not named pages/ to avoid Streamlit legacy auto-discovery
├── assets/                        # logo.png, styles.css
├── evaluation/                    # evaluate_casia.py, evaluate_doctamper.py, test_pipeline.py
├── tests/                         # pytest suite (64 tests)
├── tools/                         # setup_checkpoints.py, make_test_samples.py, make_logo.py
├── kaggle/                        # V2 training notebook + app runner notebook
└── reports/                       # only written when the user opts in
```

## How each model was reconstructed

**CASIA**: `doctamper-ai-casia-classification.ipynb`, cells 26/27/30/34.
- `generate_ela_image`: full-resolution RGB → in-memory JPEG q=90 → `ImageChops.difference` → `ImageEnhance.Brightness(255/max_diff)`. ELA is computed **before** resizing.
- Both streams: `Resize((224,224))` + `ToTensor()`. **No mean/std normalisation** (training used none).
- Class mapping `{0: Authentic, 1: Tampered}` (from `label_id` and `metadata.json`).
- Strict state-dict load: 67/67 tensors, no missing or unexpected keys.

**DocTamper**: `DocTamperAI_Clean_Segmentation.ipynb`, sections 5/7/10.
- `TF.to_tensor` + ImageNet normalisation; model returns logits; sigmoid applied once in `services/localization.py`.
- Threshold 0.80 from `metrics_and_config.json` (`best_validation_threshold`, chosen on validation).
- Backbone built with `weights=None` (the checkpoint overwrites everything, so no download is needed).
- Strict state-dict load: 272/272 tensors.

## Localization modes

- **Resize (default):** the whole image is resized to 512×512, as stated in the checkpoint metadata. Fast.
- **Tiled:** overlapping 512×512 windows at native resolution, averaged. This matches the pixel scale of the 512×512 training images, so it is better for full pages, but slower (~0.6 s per tile on CPU).

The probability map is always resized back to the analysed image, so the original, mask, heatmap and overlay stay pixel-aligned. Masks use nearest-neighbour resizing.

## DocTamper V2

| V1 problem (measured) | V2 change |
|---|---|
| 5,000 training images, 8 epochs, still improving | Fine-tune from V1 on the full training pool (time-budgeted) |
| Pixel precision 20% (BCE positive weight 57.7) | Positive weight capped at 10 |
| RGB only | + 2 JPEG recompression-error channels (q=75, 95): `services/compression_features.py` |
| No document-level answer | Patch verdict head trained on clean vs tampered 256px patches from the same documents |
| Selected at threshold 0.5, used at 0.8; grid stopped at 0.8 | Selection at best threshold; sweep 0.05–0.95 on validation |
| 500-image validation | 2,000 images unseen by V1 and V2 |

Install: `python tools/setup_checkpoints.py --v2-zip DocTamperAI_V2_Recovery.zip`. This places the checkpoint,
metrics, verdict calibration, history, sweep and figures. `config/model_config.py` then auto-selects V2
(override with `DOCTAMPER_VERSION=v1`). The notebook embeds `models/doctamper_model.py` and
`services/compression_features.py` verbatim (`tools/build_v2_notebook.py`), so training and inference stay identical.

## Testing

```bash
python -m pytest tests -q                     # 64 tests: models, V2, preprocessing, visuals, reports, scenarios
python evaluation/test_pipeline.py            # scenario smoke test + export checks
python evaluation/evaluate_casia.py           # needs the CASIA dataset -> ROC + per-format accuracy
python evaluation/evaluate_doctamper.py --sweep   # needs DocTamper LMDB -> validation threshold sweep
```

Test inputs are **synthetic** (generated by `tools/make_test_samples.py`). They check behaviour and code paths. They are not an accuracy benchmark.

## Known limitations (also shown in the app)

1. **CASIA is a natural-photo model.** CASIA v1/v2 contains photographs, not documents. On synthetic invoices it scored both the authentic and the tampered version as "Tampered". Its document scores are outside its validated domain.
2. **Format confound in CASIA.** Every TIFF image in the splits is Tampered and no Authentic image is TIFF (`config/metrics/casia_split_format_counts.json`). Lossless inputs (PNG, PDF renders, screenshots, cartoons) may be pushed towards "Tampered". This is the likely cause of the earlier "cartoon → 100% Tampered" result.
3. **DocTamper V1 is a pilot** (5,000 images, 8 epochs). Pixel false positives outnumber true positives about 4:1 on the test set.
4. **Domain screening is heuristic**, not a trained document classifier, and has not been validated on labelled data. Inputs that are not confirmed as documents get the out-of-domain warning and an "Unvalidated input" headline instead of a definitive class.
5. **Scores are not calibrated probabilities**, and the outputs are not legal evidence.

## Privacy

Uploads are processed in memory for the session. Nothing is written to disk unless the user enables **Save generated reports to server disk** in the sidebar. A public tunnel URL exposes the app to anyone who has the link.
