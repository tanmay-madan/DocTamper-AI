# DocTamper AI: what to run, in order

You need: the DocTamper dataset on Kaggle, your 2 recovery ZIPs, and this project ZIP. GPU time: about 2.5 h.

## Step 1: train V2 (Kaggle, GPU T4, ~2.5 h)
1. New Kaggle notebook → **File → Import notebook** → `kaggle/DocTamperAI_V2_Training.ipynb`.
2. Settings: **Accelerator = GPU T4 x1**, **Internet = On**.
3. **Add Input**: the DocTamper LMDB dataset + your `DocTamperAI_Segmentation_Recovery.zip` (upload it as a dataset).
4. Optional: edit `TRAIN_MINUTES` in cell 1 (default 110). The total run is about TRAIN_MINUTES + 40 min.
5. Click **Save Version → Save & Run All (Commit)**. It runs in the background, so you can close the tab.
6. When it finishes, open the version → **Output** → download `DocTamperAI_V2_Recovery.zip`.

## Step 2: run the app (Kaggle runner or locally)
- Kaggle: import `kaggle/DocTamperAI_Kaggle_Runner.ipynb`, add as inputs: this project ZIP, both V1 recovery ZIPs
  **and** `DocTamperAI_V2_Recovery.zip`. Run all cells and open the printed `trycloudflare.com` link.
- Locally:
  ```bash
  pip install -r requirements.txt
  python tools/setup_checkpoints.py --casia-zip DocTamperAI_Recovery-CASIA.zip \
      --doctamper-zip DocTamperAI_Segmentation_Recovery.zip --v2-zip DocTamperAI_V2_Recovery.zip
  streamlit run app.py
  ```
The sidebar should show **DocTamper V2 ready**.

## Step 3: for the demo / viva
- Model Performance page: V2 verdict accuracy/AUC, ROC, confusion matrix, V1 vs V2, threshold sweep, training curves.
- Demo inputs: DocTamper **test** images (in-distribution), plus one ordinary photo to show the out-of-domain warning.
- Report figures are also in the V2 ZIP under `figures/`.
- Be honest about limits: verdict calibrated per 256px patch on DocTamper data. No model guarantees correct predictions.
