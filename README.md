# DocTamper AI

**Document forgery detection and pixel-level tampering localization with deep learning.**
Upload a scanned document, photo or PDF page and get (1) a **verdict** (*Suspicious* / *No evidence of tampering*)
and (2) a **pixel map** showing which regions were edited.

![system overview](docs/figures/f1_pipeline.png)

## Results

Measured on the held-out DocTamper test set (30,000 images; 117,220 verdict patches). Thresholds were chosen on a
separate validation set; the test set was used once.

| Metric | V1 baseline | **V2 (this repo)** |
|---|---|---|
| Dice | 34.18% | **91.06%** |
| IoU | 26.10% | **85.64%** |
| Verdict accuracy | n/a | **98.40%** |
| Verdict AUC | n/a | **99.83%** |

![V1 vs V2](docs/figures/f6_v1v2.png)

On the unseen-tampering sets FCD and SCD, pixel Dice stays at 0.881 and 0.884. The verdict is weaker on FCD (89.9%
accuracy, all errors are false alarms), see the [model card](MODEL_CARD.md).

Real test examples from the evaluation (document, ground truth, V2 probability, overlay). Row 1 is a miss:

![examples](docs/figures/test_examples.png)

## How it works

![architecture](docs/figures/architecture_overview.png)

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
pip install -r requirements.txt huggingface_hub
python scripts/download_weights.py --repo <hf-username>/doctamper-ai-weights   # ~300 MB
streamlit run app_simple.py        # one-page UI
# streamlit run app.py             # full 6-page app with reports, history and performance dashboard
```

Docker: `docker build -t doctamper-ai . && docker run -p 8501:8501 -v $PWD/models/checkpoints:/app/models/checkpoints doctamper-ai`

Running on Kaggle (free T4 GPU): see [RUN_GUIDE.md](RUN_GUIDE.md) and `kaggle/`. Retrain V2 with
`kaggle/DocTamperAI_V2_Training.ipynb` (about 2.5 hours on a T4).

## Repository layout

```
app.py, app_simple.py     full app and one-page app
app_pages/, ui/           Streamlit pages and components
models/                   CASIA dual-stream CNN, ResNet-34 U-Net V1/V2, safe checkpoint loading
services/                 preprocessing, ELA, JPEG features, screening, localization, reports
evaluation/, tools/       evaluation scripts, checkpoint installer, test-sample generator
kaggle/                   V2 training notebook and Kaggle runner
tests/                    66 tests (CI skips the ones that need trained weights)
docs/                     figures and notes
```

## Limitations (read before relying on it)

- Scores are on DocTamper, whose edits are synthetic. Real forgeries, phone photos, print-and-scan copies and
  AI-generated edits are **not measured**.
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

## License

MIT, see [LICENSE](LICENSE). The DocTamper and CASIA datasets have their own licences; check them before reuse.
