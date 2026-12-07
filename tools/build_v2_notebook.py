"""
Builds kaggle/DocTamperAI_V2_Training.ipynb.

The model classes and the compression-feature function are copied verbatim from the app
(models/doctamper_model.py, services/compression_features.py) so training and inference
use identical code.  Run:  python tools/build_v2_notebook.py
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})


def strip_module(src: str) -> str:
    src = re.sub(r'^""".*?"""\n', "", src, count=1, flags=re.S)       # module docstring
    src = re.sub(r"^from __future__ import annotations\n", "", src, flags=re.M)
    return src.strip("\n")


model_src = strip_module((ROOT / "models/doctamper_model.py").read_text())
feat_src = strip_module((ROOT / "services/compression_features.py").read_text())

# ----------------------------------------------------------------------------------------------
md(r"""
# DocTamper AI: V2 training (fine-tune V1 · compression channels · patch verdict head)

**Run on Kaggle with GPU T4.** Attach:
1. The **DocTamper** LMDB dataset (folders named `...TrainingSet`, `...TestingSet`, and optionally `...FCD`, `...SCD`).
2. Your **V1 recovery ZIP** `DocTamperAI_Segmentation_Recovery.zip` (V2 starts from V1's weights and reuses V1's validation split).

**Tip:** use **Save Version → Save & Run All (Commit)**. It runs in the background, so a closed browser tab
won't kill training, and the output ZIP appears under the version's *Output* tab.

### What V2 changes, and why

| V1 problem (measured) | V2 change |
|---|---|
| Trained on 5,000 images, 8 epochs; validation Dice still rising | Fine-tune from V1 on the **whole training pool** under a fixed time budget |
| Pixel precision 20% (≈4 false pixels per true pixel); BCE positive weight 57.7 | Positive weight capped at **10** |
| RGB only: JPEG traces of edits are invisible | **+2 input channels**: JPEG recompression error at q=75 and q=95 |
| No document-level answer; CASIA (natural photos) used instead | **Patch classification head** trained on clean vs tampered 256×256 patches from the same documents |
| Checkpoint picked at threshold 0.5, used at 0.8; threshold grid stopped at 0.8 | Selection uses the best threshold; full **0.05–0.95** sweep on validation |
| Horizontal flips (mirrored text is unrealistic) | Removed; **random JPEG re-saving** (q 70–100) instead |
| 500-image validation | **2,000-image** validation, disjoint from V1 *and* V2 training |

All thresholds are chosen on **validation** data. The **test** set is used once, at the end.
""")

md("## 1. Settings (the only cell you normally edit)")
code(r"""
import os
from pathlib import Path

TRAIN_MINUTES   = 110      # training budget. Whole notebook ≈ TRAIN_MINUTES + ~40 min on a T4
CROP            = 256      # training patch size (also the verdict tile size)
BATCH_SIZE      = 16
LR              = 2e-4
WEIGHT_DECAY    = 1e-4
POS_WEIGHT_CAP  = 10.0     # V1 used 57.7 -> too many false positives
CLS_LOSS_WEIGHT = 0.5
TAMPER_FRAC_POS = 0.002    # a patch is "tampered" if >= 0.2% of its pixels are tampered; 0% = "clean"
VAL_IMAGES      = 2000     # final validation set (threshold selection)
VAL_QUICK       = 500      # subset used for checkpoint selection during training
EVAL_EVERY_MIN  = 15
TEST_LIMIT      = None     # None = full TestingSet (30,000, comparable with V1). e.g. 10000 to save ~10 min
CROSS_LIMIT     = 3000     # images per cross-domain set (FCD / SCD), if attached
NUM_WORKERS     = min(4, os.cpu_count() or 2)
SEED            = 2026

INPUT_ROOT = os.environ.get("DOCTAMPER_INPUT_ROOT", "/kaggle/input")
OUT = Path(os.environ.get("DOCTAMPER_OUT", "/kaggle/working/doctamper_v2"))
SMOKE = os.environ.get("DOCTAMPER_SMOKE") == "1"          # tiny CPU run used to test this notebook
if SMOKE:
    TRAIN_MINUTES, VAL_IMAGES, VAL_QUICK, EVAL_EVERY_MIN = 1.0, 8, 4, 0.4
    TEST_LIMIT, CROSS_LIMIT, BATCH_SIZE, NUM_WORKERS = 6, 4, 4, 0
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "figures").mkdir(exist_ok=True)
print("Output folder:", OUT, "| smoke test:", SMOKE)
""")

md("## 2. Imports and device")
code(r"""
!pip -q install lmdb 2>/dev/null || true
""")
code(r"""
import io, json, math, time, random, shutil, zipfile
import numpy as np, pandas as pd, cv2, lmdb, torch, torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from torchvision import models
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP = DEVICE.type == "cuda"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
print("torch", torch.__version__, "| device", DEVICE, torch.cuda.get_device_name(0) if AMP else "")
if not AMP and not SMOKE:
    print("WARNING: no GPU. Turn on GPU T4 in the notebook settings.")
""")

md("## 3. Shared code (identical to the app: `models/doctamper_model.py`, `services/compression_features.py`)")
code(model_src)
code(feat_src)

md("## 4. Locate the DocTamper LMDBs and the V1 recovery files")
code(r"""
def find_lmdbs(root):
    found = {}
    for cur, _, files in os.walk(root):
        if "data.mdb" in files:
            name = os.path.basename(cur).lower()
            for key in ("trainingset", "testingset", "fcd", "scd"):
                if key in name:
                    found.setdefault(key, cur)
    return found

def find_v1(root):
    want = {"doctamper_resnet34_unet_best.pth": None, "split_indices.json": None, "metrics_and_config.json": None}
    extract = OUT / "v1_recovery"; extract.mkdir(exist_ok=True)
    for cur, _, files in os.walk(root):
        for f in files:
            p = Path(cur) / f
            if f in want and want[f] is None:
                want[f] = p
            elif f.lower().endswith(".zip") and "segmentation_recovery" in f.lower():
                with zipfile.ZipFile(p) as z:
                    for n in z.namelist():
                        b = Path(n).name
                        if b in want and want[b] is None:
                            z.extract(n, extract); want[b] = extract / n
    return want

LMDBS = find_lmdbs(INPUT_ROOT)
V1 = find_v1(INPUT_ROOT)
print("LMDBs:", json.dumps(LMDBS, indent=1))
print("V1 files:", {k: str(v) if v else None for k, v in V1.items()})
assert "trainingset" in LMDBS, "DocTamper TrainingSet LMDB not found: attach the DocTamper dataset."
assert "testingset" in LMDBS, "DocTamper TestingSet LMDB not found."
if V1["doctamper_resnet34_unet_best.pth"] is None:
    print("WARNING: V1 checkpoint not found -> V2 will start from ImageNet weights (needs more time).")

# LMDB rule: a database may be open only once per process, and must NOT be open in the main
# process when DataLoader workers fork. So: workers keep one cached handle each (open_env), and the
# main process only uses short-lived handles (lmdb_txn) that are closed straight away.
from contextlib import contextmanager
_OPEN = {}

def _lmdb(path):
    return lmdb.open(path, readonly=True, lock=False, readahead=False, meminit=False, max_readers=128)

def open_env(path):
    key = (path, os.getpid())
    if key not in _OPEN:
        _OPEN[key] = _lmdb(path)
    return _OPEN[key]

@contextmanager
def lmdb_txn(path):
    key = (path, os.getpid())
    if key in _OPEN:                      # already cached in this process (num_workers=0 case)
        with _OPEN[key].begin(buffers=False) as t:
            yield t
    else:
        env = _lmdb(path)
        try:
            with env.begin(buffers=False) as t:
                yield t
        finally:
            env.close()

def count(path):
    with lmdb_txn(path) as t:
        return int(t.get(b"num-samples").decode())

def decode(txn, idx):
    ib, mb = txn.get(f"image-{idx:09d}".encode()), txn.get(f"label-{idx:09d}".encode())
    if ib is None or mb is None:
        raise KeyError(idx)
    img = cv2.cvtColor(cv2.imdecode(np.frombuffer(ib, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    mask = (cv2.imdecode(np.frombuffer(mb, np.uint8), cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8)
    return img, mask

N_TRAIN = count(LMDBS["trainingset"])
with lmdb_txn(LMDBS["trainingset"]) as t:
    im0, m0 = decode(t, 0)
print(f"TrainingSet: {N_TRAIN:,} samples | first image {im0.shape}, tampered pixels {m0.mean():.2%}")
""")

md("## 5. Leakage-free split\nV2 validation = V1's 500 validation images + new images that V1 never trained on. V2 trains on everything else.")
code(r"""
rng = np.random.default_rng(SEED)
v1_train, v1_val = set(), []
if V1["split_indices.json"]:
    s = json.loads(Path(V1["split_indices.json"]).read_text())
    v1_train, v1_val = set(s["train_indices"]), list(s["validation_indices"])
perm = rng.permutation(N_TRAIN).tolist()
extra = [i for i in perm if i not in v1_train and i not in set(v1_val)]
val_indices = (v1_val + extra)[:VAL_IMAGES]
val_set = set(val_indices)
train_pool = [i for i in perm if i not in val_set]
if SMOKE:   # fake LMDB only contains a few keys
    with lmdb_txn(LMDBS["trainingset"]) as t:
        train_pool = [i for i in train_pool if t.get(f"image-{i:09d}".encode()) is not None]
        val_indices = [i for i in val_indices if t.get(f"image-{i:09d}".encode()) is not None]
    val_set = set(val_indices)
val_quick = val_indices[:VAL_QUICK]

assert val_set.isdisjoint(train_pool) and val_set.isdisjoint(v1_train)
print(f"train pool {len(train_pool):,} | validation {len(val_indices):,} (V1-unseen, includes V1's {len(v1_val)} val) | overlap 0")
(OUT / "doctamper_v2_split_indices.json").write_text(json.dumps({
    "seed": SEED, "validation_indices": val_indices, "train_pool_size": len(train_pool),
    "note": "V2 training pool = all TrainingSet indices not in validation_indices. "
            "validation_indices never appear in V1 or V2 training."}))
""")

md("## 6. Datasets\nTraining patches are 256×256, aligned to the 8×8 JPEG grid. Half are centred on tampered pixels and half are random, giving a balanced mix of tampered and clean patches for the verdict head.")
code(r"""
def jpeg_resave(rgb, q):
    ok, enc = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), int(q)])
    return cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

def patch_label(mask_patch):
    f = float(mask_patch.mean())
    return 1.0 if f >= TAMPER_FRAC_POS else (0.0 if f == 0 else -1.0)   # -1 = ambiguous, ignored

def pad_to(img, mask, size):
    h, w = mask.shape
    if h >= size and w >= size:
        return img, mask
    ph, pw = max(0, size - h), max(0, size - w)
    return (cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REFLECT_101),
            cv2.copyMakeBorder(mask, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0))

class PatchTrainDataset(Dataset):
    def __init__(self, path, indices):
        self.path, self.indices = path, list(indices)
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, i):
        with open_env(self.path).begin(buffers=False) as t:     # one cached handle per worker process
            img, mask = decode(t, self.indices[i])
        if random.random() < 0.5:                       # realistic re-saving of the whole page
            img = jpeg_resave(img, random.randint(70, 100))
        img, mask = pad_to(img, mask, CROP)
        h, w = mask.shape
        ys, xs = np.nonzero(mask)
        if len(ys) and random.random() < 0.5:           # centre on a tampered pixel
            k = random.randrange(len(ys)); y0, x0 = ys[k] - CROP // 2, xs[k] - CROP // 2
        else:
            y0, x0 = random.randint(0, h - CROP), random.randint(0, w - CROP)
        y0 = int(np.clip(y0, 0, h - CROP)) // 8 * 8      # keep the JPEG grid aligned
        x0 = int(np.clip(x0, 0, w - CROP)) // 8 * 8
        pi, pm = img[y0:y0 + CROP, x0:x0 + CROP], mask[y0:y0 + CROP, x0:x0 + CROP]
        x = build_input(np.ascontiguousarray(pi), MEAN, STD, with_compression=True)
        return torch.from_numpy(x), torch.from_numpy(pm[None].astype(np.float32)), torch.tensor(patch_label(pm))

EVAL_SIZE = 512
class FullImageDataset(Dataset):
    # Whole 512x512 images (no augmentation) for pixel metrics + 4 verdict quadrants.
    def __init__(self, path, indices):
        self.path, self.indices = path, list(indices)
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, i):
        with open_env(self.path).begin(buffers=False) as t:
            img, mask = decode(t, self.indices[i])
        img, mask = pad_to(img, mask, EVAL_SIZE)
        img, mask = img[:EVAL_SIZE, :EVAL_SIZE], mask[:EVAL_SIZE, :EVAL_SIZE]
        x = build_input(np.ascontiguousarray(img), MEAN, STD, with_compression=True)
        return torch.from_numpy(x), torch.from_numpy(mask[None].astype(np.float32))

def loader(ds, shuffle, bs=BATCH_SIZE):
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=NUM_WORKERS, pin_memory=AMP,
                      persistent_workers=NUM_WORKERS > 0, drop_last=shuffle)

train_ds = PatchTrainDataset(LMDBS["trainingset"], train_pool)
xb, mb, lb = next(iter(loader(train_ds, True)))
print("batch:", tuple(xb.shape), tuple(mb.shape), "| patch labels:", lb.tolist())
print("RGB channel range:", float(xb[:, :3].min()), float(xb[:, :3].max()),
      "| compression channels range:", float(xb[:, 3:].min()), float(xb[:, 3:].max()))
""")

md("## 7. Model (initialised from V1), loss, and positive-pixel weight")
code(r"""
def estimate_ratio(path, indices, n=400):
    pos = tot = 0
    with lmdb_txn(path) as t:
        for i in indices[:n]:
            _, m = decode(t, i); pos += int(m.sum()); tot += m.size
    return (tot - pos) / max(pos, 1)

ratio = estimate_ratio(LMDBS["trainingset"], train_pool)
POS_WEIGHT = float(min(ratio, POS_WEIGHT_CAP))
print(f"negative/positive pixel ratio {ratio:.1f} -> BCE pos_weight {POS_WEIGHT}")

model = ResNet34UNetV2(pretrained=V1["doctamper_resnet34_unet_best.pth"] is None)
if V1["doctamper_resnet34_unet_best.pth"]:
    v1_ckpt = torch.load(V1["doctamper_resnet34_unet_best.pth"], map_location="cpu", weights_only=True)
    rep = model.init_from_v1(v1_ckpt["model_state_dict"])
    print(f"Initialised from V1: {rep['loaded']} tensors copied, new: {rep['new']}")
model = model.to(DEVICE).to(memory_format=torch.channels_last)
print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")

class SegLoss(nn.Module):
    def __init__(self, pos_weight):
        super().__init__(); self.register_buffer("pw", torch.tensor([pos_weight]))
    def forward(self, logits, target):
        bce = nn.functional.binary_cross_entropy_with_logits(logits, target, pos_weight=self.pw)
        p = torch.sigmoid(logits).flatten(1); t = target.flatten(1)
        dice = (2 * (p * t).sum(1) + 1.0) / (p.sum(1) + t.sum(1) + 1.0)
        return 0.5 * bce + 0.5 * (1 - dice.mean())

seg_loss = SegLoss(POS_WEIGHT).to(DEVICE)
def cls_loss(logit, label):
    keep = label >= 0
    if keep.sum() == 0:
        return logit.sum() * 0
    return nn.functional.binary_cross_entropy_with_logits(logit[keep], label[keep])
""")

md("## 8. Evaluation function (pixel metrics at many thresholds + patch verdict)")
code(r"""
SWEEP = [round(t, 2) for t in np.arange(0.05, 0.951, 0.05)]

def heuristic_patch_score(prob):           # V1-style verdict from the heatmap (for comparison)
    return nn.functional.avg_pool2d(prob, 9, stride=1, padding=4, count_include_pad=False).amax(dim=(1, 2, 3))

@torch.inference_mode()
def evaluate(net, path, indices, thresholds=SWEEP, rgb_only=False, bs=8):
    net.eval()
    th = torch.tensor(thresholds, device=DEVICE).view(1, -1, 1, 1)
    K = len(thresholds)
    dice_sum = torch.zeros(K, device=DEVICE); iou_sum = torch.zeros(K, device=DEVICE)
    tp = torch.zeros(K, device=DEVICE, dtype=torch.float64); fp = tp.clone(); fn = tp.clone(); tn = tp.clone()
    n, cls_scores, heur_scores, labels = 0, [], [], []
    for x, m in loader(FullImageDataset(path, indices), False, bs):
        x, m = x.to(DEVICE, non_blocking=True), m.to(DEVICE, non_blocking=True)
        xin = x[:, :3] if rgb_only else x
        with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=AMP):
            seg, _ = split_outputs(net(xin.contiguous(memory_format=torch.channels_last)))
        prob = torch.sigmoid(seg.float())
        pred = prob >= th; g = (m >= 0.5)
        inter = (pred & g).flatten(2).sum(2).float(); ps = pred.flatten(2).sum(2).float(); gs = g.flatten(2).sum(2).float()
        dice_sum += ((2 * inter + 1e-7) / (ps + gs + 1e-7)).sum(0)
        iou_sum += ((inter + 1e-7) / (ps + gs - inter + 1e-7)).sum(0)
        tp += inter.sum(0).double(); fp += (ps - inter).sum(0).double(); fn += (gs - inter).sum(0).double()
        tn += (pred.shape[-1] * pred.shape[-2] - ps - gs + inter).sum(0).double()
        n += x.shape[0]
        # 4 quadrants per image -> verdict tiles (features already computed on the aligned full image)
        q = CROP
        xq = xin.unfold(2, q, q).unfold(3, q, q).permute(0, 2, 3, 1, 4, 5).reshape(-1, xin.shape[1], q, q)
        mq = m.unfold(2, q, q).unfold(3, q, q).permute(0, 2, 3, 1, 4, 5).reshape(-1, 1, q, q)
        with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=AMP):
            seg_q, logit_q = split_outputs(net(xq.contiguous(memory_format=torch.channels_last)))
        heur_scores += heuristic_patch_score(torch.sigmoid(seg_q.float())).cpu().tolist()
        cls_scores += (torch.sigmoid(logit_q.float()).cpu().tolist() if logit_q is not None else [float("nan")] * len(mq))
        frac = mq.flatten(1).mean(1).cpu().numpy()
        labels += [1 if f >= TAMPER_FRAC_POS else (0 if f == 0 else -1) for f in frac]
    tpc, fpc, fnc = tp.cpu().numpy(), fp.cpu().numpy(), fn.cpu().numpy()
    return {
        "n": n, "thresholds": list(thresholds),
        "dice": (dice_sum / n).cpu().tolist(), "iou": (iou_sum / n).cpu().tolist(),
        "pixel_precision": (tpc / np.maximum(tpc + fpc, 1)).tolist(), "pixel_recall": (tpc / np.maximum(tpc + fnc, 1)).tolist(),
        "TP": tpc.tolist(), "FP": fpc.tolist(), "FN": fnc.tolist(), "TN": tn.cpu().numpy().tolist(),
        "patch_cls": np.array(cls_scores), "patch_heur": np.array(heur_scores), "patch_label": np.array(labels),
    }

def verdict_metrics(scores, labels, thr):
    keep = (labels >= 0) & ~np.isnan(scores)
    s, y = scores[keep], labels[keep].astype(int)
    if len(np.unique(y)) < 2:
        return {"n": int(len(y)), "note": "only one class present"}
    p = (s >= thr).astype(int)
    tn_, fp_, fn_, tp_ = confusion_matrix(y, p, labels=[0, 1]).ravel()
    prec = tp_ / max(tp_ + fp_, 1); rec = tp_ / max(tp_ + fn_, 1)
    return {"n": int(len(y)), "n_tampered": int(y.sum()), "n_clean": int((y == 0).sum()), "threshold": float(thr),
            "auc": float(roc_auc_score(y, s)), "accuracy": float((p == y).mean()),
            "balanced_accuracy": float(0.5 * (tp_ / max(tp_ + fn_, 1) + tn_ / max(tn_ + fp_, 1))),
            "precision": float(prec), "recall": float(rec), "f1": float(2 * prec * rec / max(prec + rec, 1e-9)),
            "confusion_matrix": [[int(tn_), int(fp_)], [int(fn_), int(tp_)]]}

def youden_threshold(scores, labels):
    keep = (labels >= 0) & ~np.isnan(scores)
    fpr, tpr, thr = roc_curve(labels[keep].astype(int), scores[keep])
    j = int(np.argmax(tpr - fpr))
    return float(min(max(thr[j], 1e-4), 0.9999))
""")

md("## 9. Train under a fixed time budget\nThe learning rate follows warm-up, then cosine decay over **elapsed time**, so the run always finishes when the budget ends. A quick validation runs every `EVAL_EVERY_MIN` minutes. The best checkpoint is chosen by the **mean of the best-threshold Dice and the verdict AUC** on validation.")
code(r"""
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scaler = torch.amp.GradScaler("cuda", enabled=AMP)
train_loader = loader(train_ds, True)
BEST, LAST = OUT / "doctamper_v2_best.pth", OUT / "doctamper_v2_last.pth"
history, best_score, step, seen = [], -1.0, 0, 0
t0 = last_eval = time.time(); run_loss = run_seg = run_cls = 0.0; run_n = 0
budget = TRAIN_MINUTES * 60
it = iter(train_loader)

def save(path, extra):
    torch.save({"model_state_dict": model.state_dict(), "architecture": "ResNet34UNetV2", "image_size": 512,
                "crop_size": CROP, "input_channels": 5, "normalization": "ImageNet",
                "compression_qualities": list(JPEG_QUALITIES), "pos_weight": POS_WEIGHT, **extra}, path)

while time.time() - t0 < budget:
    try:
        x, m, lab = next(it)
    except StopIteration:
        it = iter(train_loader); x, m, lab = next(it)
    frac = (time.time() - t0) / budget
    lr = LR * min(1.0, (step + 1) / 300) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac)))
    for g in opt.param_groups:
        g["lr"] = lr
    model.train()
    x = x.to(DEVICE, non_blocking=True).contiguous(memory_format=torch.channels_last)
    m, lab = m.to(DEVICE, non_blocking=True), lab.to(DEVICE, non_blocking=True)
    opt.zero_grad(set_to_none=True)
    with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=AMP):
        seg, logit = model(x)
        ls, lc = seg_loss(seg.float(), m), cls_loss(logit.float(), lab)
        loss = ls + CLS_LOSS_WEIGHT * lc
    scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
    step += 1; seen += x.shape[0]
    run_loss += loss.item(); run_seg += ls.item(); run_cls += lc.item(); run_n += 1
    if step % 100 == 0:
        el = time.time() - t0
        print(f"step {step:6d} | {seen / el:6.1f} patches/s | loss {run_loss / run_n:.4f} | lr {lr:.2e} | "
              f"{el / 60:5.1f}/{TRAIN_MINUTES} min")
    if time.time() - last_eval >= EVAL_EVERY_MIN * 60 or time.time() - t0 >= budget:
        r = evaluate(model, LMDBS["trainingset"], val_quick)
        bi = int(np.argmax(r["dice"]))
        auc = verdict_metrics(r["patch_cls"], r["patch_label"], 0.5).get("auc", float("nan"))
        score = 0.5 * r["dice"][bi] + 0.5 * (auc if not np.isnan(auc) else 0)
        row = {"eval": len(history) + 1, "minutes": round((time.time() - t0) / 60, 1), "steps": step, "patches_seen": seen,
               "train_loss": run_loss / max(run_n, 1), "train_seg_loss": run_seg / max(run_n, 1),
               "train_cls_loss": run_cls / max(run_n, 1), "val_dice_at_0_5": r["dice"][SWEEP.index(0.5)],
               "val_iou_at_0_5": r["iou"][SWEEP.index(0.5)], "val_best_threshold": SWEEP[bi],
               "val_dice_at_best": r["dice"][bi], "val_iou_at_best": r["iou"][bi], "val_verdict_auc": auc,
               "selection_score": score, "learning_rate": lr}
        history.append(row); run_loss = run_seg = run_cls = 0.0; run_n = 0
        print("VALIDATION", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
        save(LAST, {"steps": step})
        if score > best_score:
            best_score = score; save(BEST, {"steps": step, "selection_score": score})
            print("  -> new best checkpoint")
        last_eval = time.time()

history_df = pd.DataFrame(history)
history_df.to_csv(OUT / "doctamper_v2_training_history.csv", index=False)
print(f"Training finished: {step} steps, {seen:,} patches, best selection score {best_score:.4f}")
history_df
""")

md("## 10. Final validation: choose thresholds (validation only)")
code(r"""
model.load_state_dict(torch.load(BEST, map_location=DEVICE, weights_only=True)["model_state_dict"])
val = evaluate(model, LMDBS["trainingset"], val_indices)
SEG_THR = SWEEP[int(np.argmax(val["dice"]))]
CLS_THR = youden_threshold(val["patch_cls"], val["patch_label"])
val_verdict = verdict_metrics(val["patch_cls"], val["patch_label"], CLS_THR)
i = SWEEP.index(SEG_THR)
print(f"Pixel threshold (max validation Dice): {SEG_THR} -> Dice {val['dice'][i]:.4f}, IoU {val['iou'][i]:.4f}, "
      f"P {val['pixel_precision'][i]:.4f}, R {val['pixel_recall'][i]:.4f}")
print(f"Verdict threshold (Youden J on validation): {CLS_THR:.4f}")
print("Validation verdict:", json.dumps(val_verdict, indent=1))
(OUT / "doctamper_v2_threshold_sweep_validation.json").write_text(json.dumps({
    "split": "validation", "n": val["n"], "threshold": SWEEP, "dice": val["dice"], "iou": val["iou"],
    "pixel_precision": val["pixel_precision"], "pixel_recall": val["pixel_recall"], "selected": SEG_THR}))
""")

md("## 11. V1 vs V2 on the identical validation set")
code(r"""
v1_cmp = None
if V1["doctamper_resnet34_unet_best.pth"]:
    v1 = ResNet34UNet(pretrained=False)
    v1.load_state_dict(v1_ckpt["model_state_dict"]); v1 = v1.to(DEVICE).to(memory_format=torch.channels_last)
    r1 = evaluate(v1, LMDBS["trainingset"], val_indices, rgb_only=True)
    k = SWEEP.index(0.8)
    v1_cmp = {"v1_dice_at_0_8": r1["dice"][k], "v1_iou_at_0_8": r1["iou"][k],
              "v1_precision_at_0_8": r1["pixel_precision"][k], "v1_recall_at_0_8": r1["pixel_recall"][k],
              "v1_best_dice": max(r1["dice"]), "v1_heatmap_verdict_auc": verdict_metrics(r1["patch_heur"], r1["patch_label"], 0.5).get("auc"),
              "v2_dice": val["dice"][i], "v2_iou": val["iou"][i], "v2_precision": val["pixel_precision"][i],
              "v2_recall": val["pixel_recall"][i], "v2_verdict_auc": val_verdict.get("auc"),
              "v2_heatmap_verdict_auc": verdict_metrics(val["patch_heur"], val["patch_label"], 0.5).get("auc"), "n": val["n"]}
    del v1; torch.cuda.empty_cache() if AMP else None
    print(json.dumps(v1_cmp, indent=1))
""")

md("## 12. Held-out TEST (used once) + cross-domain sets")
code(r"""
n_test = count(LMDBS["testingset"])
test_idx = list(range(n_test))[:TEST_LIMIT] if TEST_LIMIT else list(range(n_test))
t_start = time.time()
test = evaluate(model, LMDBS["testingset"], test_idx, thresholds=[SEG_THR])
test_verdict = verdict_metrics(test["patch_cls"], test["patch_label"], CLS_THR)
test_pixel = {"test_dice": test["dice"][0], "test_iou": test["iou"][0], "pixel_precision": test["pixel_precision"][0],
              "pixel_recall": test["pixel_recall"][0], "TP": int(test["TP"][0]), "FP": int(test["FP"][0]),
              "FN": int(test["FN"][0]), "TN": int(test["TN"][0]), "threshold": SEG_THR, "test_samples": test["n"]}
print(f"TEST ({test['n']:,} images, {time.time() - t_start:.0f}s)")
print("pixel:", json.dumps(test_pixel, indent=1))
print("verdict:", json.dumps(test_verdict, indent=1))

cross = {}
for key in ("fcd", "scd"):
    if key in LMDBS:
        idx = list(range(min(count(LMDBS[key]), CROSS_LIMIT)))
        r = evaluate(model, LMDBS[key], idx, thresholds=[SEG_THR])
        cross[key.upper()] = {"n": r["n"], "dice": r["dice"][0], "iou": r["iou"][0], "pixel_precision": r["pixel_precision"][0],
                              "pixel_recall": r["pixel_recall"][0], "verdict": verdict_metrics(r["patch_cls"], r["patch_label"], CLS_THR)}
        print(key.upper(), json.dumps(cross[key.upper()], indent=1))
""")

md("## 13. Figures for the report")
code(r"""
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": .3})
F = OUT / "figures"

if len(history_df):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    ax[0].plot(history_df.minutes, history_df.train_loss, "o-", label="train loss (total)")
    ax[0].plot(history_df.minutes, history_df.train_seg_loss, "o-", label="train seg loss")
    ax[0].plot(history_df.minutes, history_df.train_cls_loss, "o-", label="train verdict loss")
    ax[0].set_xlabel("minutes"); ax[0].legend(); ax[0].set_title("Training loss")
    ax[1].plot(history_df.minutes, history_df.val_dice_at_best, "o-", label="val Dice (best thr)")
    ax[1].plot(history_df.minutes, history_df.val_iou_at_best, "o-", label="val IoU (best thr)")
    ax[1].plot(history_df.minutes, history_df.val_verdict_auc, "o-", label="val verdict AUC")
    ax[1].set_xlabel("minutes"); ax[1].legend(); ax[1].set_title(f"Validation (quick subset, n={VAL_QUICK})")
    plt.tight_layout(); plt.savefig(F / "training_curves.png"); plt.show()

fig, ax = plt.subplots(figsize=(7, 4))
for k in ("dice", "iou", "pixel_precision", "pixel_recall"):
    ax.plot(SWEEP, val[k], "o-", ms=3, label=k)
ax.axvline(SEG_THR, ls="--", c="k", label=f"selected {SEG_THR}")
ax.set_xlabel("threshold"); ax.set_title(f"Validation threshold sweep (n={val['n']})"); ax.legend()
plt.tight_layout(); plt.savefig(F / "threshold_sweep.png"); plt.show()

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for name, d, s in (("validation", val, val_verdict), ("test", test, test_verdict)):
    kp = (d["patch_label"] >= 0) & ~np.isnan(d["patch_cls"])
    if len(np.unique(d["patch_label"][kp])) == 2:
        fpr, tpr, _ = roc_curve(d["patch_label"][kp], d["patch_cls"][kp])
        ax[0].plot(fpr, tpr, label=f"{name} AUC={s['auc']:.3f}")
ax[0].plot([0, 1], [0, 1], "k--", lw=1); ax[0].set_xlabel("FPR"); ax[0].set_ylabel("TPR"); ax[0].legend(); ax[0].set_title("Patch verdict ROC")
if "confusion_matrix" in test_verdict:
    cm = np.array(test_verdict["confusion_matrix"])
    ax[1].imshow(cm, cmap="Blues"); ax[1].grid(False)
    for (r_, c_), v in np.ndenumerate(cm):
        ax[1].text(c_, r_, f"{v:,}", ha="center", va="center", fontsize=13)
    ax[1].set_xticks([0, 1], ["pred clean", "pred tampered"]); ax[1].set_yticks([0, 1], ["clean", "tampered"])
    ax[1].set_title(f"Test verdict confusion (acc {test_verdict['accuracy']:.3f})")
plt.tight_layout(); plt.savefig(F / "verdict_roc_confusion.png"); plt.show()

if v1_cmp:
    labels_ = ["Dice", "IoU", "Pixel precision", "Pixel recall"]
    v1v = [v1_cmp["v1_dice_at_0_8"], v1_cmp["v1_iou_at_0_8"], v1_cmp["v1_precision_at_0_8"], v1_cmp["v1_recall_at_0_8"]]
    v2v = [v1_cmp["v2_dice"], v1_cmp["v2_iou"], v1_cmp["v2_precision"], v1_cmp["v2_recall"]]
    xx = np.arange(4); fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(xx - .2, v1v, .4, label="V1 (t=0.80)"); ax.bar(xx + .2, v2v, .4, label=f"V2 (t={SEG_THR})")
    for j, (a, b) in enumerate(zip(v1v, v2v)):
        ax.text(j - .2, a + .01, f"{a:.2f}", ha="center"); ax.text(j + .2, b + .01, f"{b:.2f}", ha="center")
    ax.set_xticks(xx, labels_); ax.set_ylim(0, 1.05); ax.legend(); ax.set_title(f"V1 vs V2, same validation set (n={v1_cmp['n']})")
    plt.tight_layout(); plt.savefig(F / "v1_vs_v2.png"); plt.show()

# qualitative test examples
ds = FullImageDataset(LMDBS["testingset"], test_idx[:6])
fig, axes = plt.subplots(len(ds), 4, figsize=(14, 3.4 * len(ds)))
axes = np.atleast_2d(axes)
model.eval()
for r_, (x, m) in enumerate(ds):
    with torch.inference_mode():
        seg, _ = model(x[None].to(DEVICE))
    p = torch.sigmoid(seg.float())[0, 0].cpu().numpy()
    rgb = np.clip(x[:3].numpy().transpose(1, 2, 0) * np.array(STD) + np.array(MEAN), 0, 1)
    for c_, (im, t_) in enumerate([(rgb, "document"), (m[0].numpy(), "ground truth"), (p, "V2 probability"), (None, "overlay")]):
        a = axes[r_, c_]; a.axis("off"); a.set_title(t_)
        if im is None:
            a.imshow(rgb); a.imshow(p >= SEG_THR, cmap="Reds", alpha=.45)
        else:
            a.imshow(im, cmap=None if c_ == 0 else ("gray" if c_ == 1 else "turbo"), vmin=0, vmax=1)
plt.tight_layout(); plt.savefig(F / "test_examples.png"); plt.show()
""")

md("## 14. Export the V2 package for the app\nDownload `DocTamperAI_V2_Recovery.zip` from the Output panel and put it next to the other recovery ZIPs. The app's `tools/setup_checkpoints.py` installs it and switches the app to V2 automatically.")
code(r"""
def to_py(o):
    if isinstance(o, dict): return {k: to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [to_py(v) for v in o]
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, (np.integer,)): return int(o)
    return o

ck = torch.load(BEST, map_location="cpu", weights_only=True)
final_ckpt = OUT / "doctamper_v2_best.pth"
ck.update({"threshold": float(SEG_THR), "cls_threshold": float(CLS_THR), "best_val_dice": float(val["dice"][i])})
torch.save(ck, final_ckpt)

metrics = to_py({
    "dataset": "DocTamper", "architecture": "ResNet34 U-Net V2 (RGB + 2 JPEG-recompression channels, patch verdict head)",
    "image_size": 512, "crop_size": CROP, "normalization": "ImageNet + log recompression error (q=75, 95)",
    "positive_pixel_weight": POS_WEIGHT, "best_validation_threshold": SEG_THR, "verdict_threshold": CLS_THR,
    "best_validation_dice": val["dice"][i], "validation_samples": val["n"], "training_pool": len(train_pool),
    "patches_seen": seen, "training_minutes": TRAIN_MINUTES, "initialised_from": "V1" if V1["doctamper_resnet34_unet_best.pth"] else "ImageNet",
    "validation_pixel_metrics": {"dice": val["dice"][i], "iou": val["iou"][i], "pixel_precision": val["pixel_precision"][i], "pixel_recall": val["pixel_recall"][i]},
    "held_out_test_metrics": test_pixel, "cross_domain": cross, "validation_comparison_v1_v2": v1_cmp,
    "image_level_verdict": {"validation": val_verdict, "test": test_verdict},
    "smoke_test": SMOKE,
})
(OUT / "doctamper_v2_metrics.json").write_text(json.dumps(metrics, indent=2))

kp = (val["patch_label"] >= 0) & ~np.isnan(val["patch_cls"])
roc_v = roc_curve(val["patch_label"][kp], val["patch_cls"][kp]) if len(np.unique(val["patch_label"][kp])) == 2 else ([], [], [])
kt = (test["patch_label"] >= 0) & ~np.isnan(test["patch_cls"])
roc_t = roc_curve(test["patch_label"][kt], test["patch_cls"][kt]) if len(np.unique(test["patch_label"][kt])) == 2 else ([], [], [])
def thin(a, n=300):
    a = np.asarray(a); return a[np.linspace(0, len(a) - 1, min(n, len(a))).astype(int)].tolist() if len(a) else []
(OUT / "doctamper_v2_verdict.json").write_text(json.dumps(to_py({
    "cls_threshold": CLS_THR, "tile_size": CROP, "tamper_fraction_positive": TAMPER_FRAC_POS,
    "definition": "Patch head probability on 256x256 tiles aligned to the JPEG grid; a document is 'Suspicious' "
                  "if any tile >= cls_threshold. Threshold = Youden J on validation patches.",
    "label_definition": "tampered = >=0.2% tampered pixels in the tile; clean = 0 tampered pixels (ambiguous tiles ignored). "
                        "Clean tiles come from untouched regions of DocTamper documents.",
    "validation": val_verdict, "test": test_verdict,
    "roc_validation": {"fpr": thin(roc_v[0]), "tpr": thin(roc_v[1])}, "roc_test": {"fpr": thin(roc_t[0]), "tpr": thin(roc_t[1])},
}), indent=2))

zip_path = OUT.parent / "DocTamperAI_V2_Recovery.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for f in ["doctamper_v2_best.pth", "doctamper_v2_metrics.json", "doctamper_v2_verdict.json",
              "doctamper_v2_training_history.csv", "doctamper_v2_threshold_sweep_validation.json",
              "doctamper_v2_split_indices.json"]:
        z.write(OUT / f, f)
    for f in (OUT / "figures").glob("*.png"):
        z.write(f, f"figures/{f.name}")
print("Created", zip_path, f"({zip_path.stat().st_size / 1e6:.1f} MB)")
print(json.dumps({"V2 test Dice": test_pixel["test_dice"], "V2 test IoU": test_pixel["test_iou"],
                  "V2 test verdict accuracy": test_verdict.get("accuracy"), "V2 test verdict AUC": test_verdict.get("auc")}, indent=1))
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}, "accelerator": "GPU"},
      "nbformat": 4, "nbformat_minor": 5}
out = ROOT / "kaggle" / "DocTamperAI_V2_Training.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("Wrote", out, len(cells), "cells")
