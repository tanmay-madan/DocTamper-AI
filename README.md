<p align="center">
  <img src="docs/figures/hero.png" alt="DocTamper AI: document forgery detection and tampering localization" width="100%">
</p>

<p align="center">
  <a href="https://github.com/tanmay-madan/DocTamper-AI/actions"><img alt="CI" src="https://github.com/tanmay-madan/DocTamper-AI/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-ResNet--34%20U--Net-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="Streamlit" src="https://img.shields.io/badge/app-Streamlit-FF4B4B?logo=streamlit&logoColor=white">
  <img alt="Tests" src="https://img.shields.io/badge/tests-66%20passing-2ea44f">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-blue">
</p>

<p align="center">
  <b>Upload a scanned document, photo or PDF page and get a verdict and a pixel map of the edited regions.</b><br>
  <a href="docs/DocTamper_AI_Report_Tanmay_Madan_CVPR.pdf">Report (PDF)</a> ·
  <a href="MODEL_CARD.md">Model card</a> ·
  <a href="https://github.com/tanmay-madan/DocTamper-AI/releases/tag/v1.0">Download weights</a> ·
  <a href="#quick-start">Quick start</a>
</p>

---

## Highlights

| | |
|---|---|
| **Verdict** | *Suspicious* or *No evidence of tampering* for the whole page |
| **Localization** | Pixel mask, probability heatmap and overlay showing which regions were edited |
| **Model** | ResNet-34 U-Net with a 5-channel input (RGB + two JPEG recompression-error maps) and a patch verdict head |
| **Result** | **91.06% Dice**, **85.64% IoU**, **98.40% verdict accuracy**, **99.83% AUC** on 30,000 held-out test images |
| **Honest evaluation** | Thresholds fixed on validation, test set used once, two extra unseen-tampering test sets, failure cases documented |
| **Engineering** | Streamlit app, PDF/JSON reports, Docker, GitHub Actions CI, 66 tests, weights on GitHub Releases |

## Results

Measured on the held-out DocTamper test set (30,000 images; 117,220 verdict patches). Thresholds were chosen on a
separate validation set; the test set was used once.

| Metric | V1 baseline | **V2 (this repo)** |
|---|---|---|
| Dice | 34.18% | **91.06%** |
| IoU | 26.10% | **85.64%** |
| Pixel precision | 20.18% | **91.05%** |
| Verdict accuracy | n/a | **98.40%** |
| Verdict AUC | n/a | **99.83%** |

<p align="center"><img src="docs/figures/f6_v1v2.png" width="48%"> <img src="docs/figures/f8_cross.png" width="48%"></p>

Left: V1 against V2 on the test set. Right: V2 on validation, test and the unseen-tampering sets FCD and SCD (Dice 0.881
and 0.884). The verdict is weaker on FCD (89.9% accuracy, all errors are false alarms), see the [model card](MODEL_CARD.md).

### Real test examples

Document, ground truth, V2 probability and overlay, taken from the evaluation run. **Row 1 is a miss**, kept on purpose.

<p align="center"><img src="docs/figures/test_examples.png" width="85%"></p>

### Evaluation details

<p align="center"><img src="docs/figures/threshold_sweep.png" width="48%"> <img src="docs/figures/f5_curves.png" width="48%"></p>
<p align="center"><img src="docs/figures/verdict_roc_confusion.png" width="92%"></p>

Left to right: validation threshold sweep (0.90 chosen), training behaviour, then patch-verdict ROC and test confusion matrix.

## How it works

<p align="center"><img src="docs/figures/architecture_overview.png" width="85%"></p>

<p align="center"><img src="docs/figures/f1_pipeline.png" width="45%"> <img src="docs/figures/f4_arch.png" width="45%"></p>

- **DocTamper V2** (main): ResNet-34 U-Net with a **5-channel input** (RGB + JPEG recompression-error maps at
  quality 75 and 95) and a **patch verdict head**. A page is cut into 256 x 256 tiles; one flagged tile makes the page
  *Suspicious*. The decoder gives the pixel mask.
- **CASIA dual-stream CNN** (supporting): RGB + Error Level Analysis streams, one image-level score. Trained on photos, so
  it is shown as extra evidence and does **not** decide the verdict.
- **Clean examples without a clean dataset:** untouched regions of DocTamper images (known from the masks) are the
  authentic patches, so clean and tampered patches share the same source and compression pipeline.
- **Document screening** rejects inputs that do not look like documents, and a **low-confidence warning** appears when a
  Suspicious result comes from a file with no JPEG history (born-digital PDF renders, lossless images).

## Quick start

```bash
git clone https://github.com/tanmay-madan/DocTamper-AI.git && cd DocTamper-AI
pip install -r requirements.txt
python scripts/download_weights.py   # ~390 MB, from the GitHub Release
streamlit run app_simple.py          # one-page UI
# streamlit run app.py               # full 6-page app with reports, history and performance dashboard
```

Docker: `docker build -t doctamper-ai . && docker run -p 8501:8501 -v $PWD/models/checkpoints:/app/models/checkpoints doctamper-ai`

Running on Kaggle (free T4 GPU): see [RUN_GUIDE.md](RUN_GUIDE.md) and `kaggle/`. Retrain V2 with
`kaggle/DocTamperAI_V2_Training.ipynb` (about 2 hours on a T4).

## Repository layout

```
app.py, app_simple.py     full app and one-page app
app_pages/, ui/           Streamlit pages and components
models/                   CASIA dual-stream CNN, ResNet-34 U-Net V1/V2, safe checkpoint loading
services/                 preprocessing, ELA, JPEG features, screening, localization, reports
evaluation/, tools/       evaluation scripts, checkpoint installer, test-sample generator
kaggle/                   V2 training notebook and Kaggle runner
config/metrics/           real training history, thresholds and metrics of the deployed model
tests/                    66 tests (CI skips the ones that need trained weights)
docs/                     report, figures and notes
```

## Limitations (read before relying on it)

- Scores are on DocTamper, whose edits are synthetic. Real forgeries, phone photos, print-and-scan copies and
  AI-generated edits are **not** measured.
- Clean patches come from untouched regions of tampered documents, not from fully authentic documents.
- Born-digital files can trigger false alarms because they differ from the JPEG-compressed training data. On three
  synthetic clean pages, the same content had about 65% of its area flagged as a lossless PNG but about 2.5% as a JPEG
  (quality 90). The app shows a low-confidence warning for these inputs; no automatic fix is validated yet.
- Document screening is a heuristic, not a trained classifier.
- This is decision support, not legal or forensic proof.

## Tests

```bash
python -m pytest -q        # 66 pass with weights installed; 30 pass, 36 skip without them
```

## References

U-Net (Ronneberger 2015), ResNet (He 2016), DocTamper (Qu et al., CVPR 2023), CASIA tampering dataset (Dong et al. 2013),
Error Level Analysis (Krawetz 2007).

## Author and license

Built by [Tanmay Madan](https://github.com/tanmay-madan). MIT, see [LICENSE](LICENSE). The DocTamper and CASIA datasets have
their own licences; check them before reuse.
