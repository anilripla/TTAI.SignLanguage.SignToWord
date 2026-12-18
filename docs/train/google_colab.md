---
title: Training on Google Colab
description: This section will provide instructions on training on Google Colab
parent: Train
nav_order: 1
---

# Training Your Sign Language Model on Google Colab (GitHub Workflow)

This guide walks through uploading preprocessed `.npy` landmark cache to Google Drive, cloning the ``TTSignToWord`` GitHub repository directly into Google Colab, and running `train.training_run` from the model folder with automatic checkpointing.

![Media Pipe Body Pose](../images/google_colab.png)

---

## Step 1: Prepare & Upload the Dataset Cache

Because `training_run.py` trains directly on extracted landmark arrays, you **do not** need to upload raw `.mp4` videos or MediaPipe `.task` files.

### 1. Zip Preprocessed Dataset
On a local PC (inside `D:\ASL_Citizen` or your `DATA_DIR`), select only these two folders and compress them into a single file named **`asl_data.zip`**:
* `processed_cache/` (contains all `{video_stem}.npy` files)
* `splits/` (contains `train.csv` and `val.csv`)

Make sure ``asl_data.zip`` doesn't contain a top-level ``asl_data/`` folder inside it. If it does, unzipping it into ``/content/asl_data`` will create a nested ``/content/asl_data/asl_data/`` directory. Also check for additional ``processed_cache/`` and ``splits/`` folders to prevent nested folders.

### 2. Upload `asl_data.zip` to Google Drive
1. Open [Google Drive](https://workspace.google.com/products/drive/).
2. Create a folder named **`ASL_Training`**.
3. Upload **`asl_data.zip`** into `MyDrive/ASL_Training/`.

---

## Step 2: Configure Your Google Colab GPU Runtime

1. Open [Google Colab](https://colab.research.google.com/) and click **New notebook**.
2. In the top menu, go to **Runtime → Change runtime type**.
3. Under **Hardware accelerator**, select **T4 GPU** (or **L4 / A100 GPU** if available).
4. Click **Save**, then click **Connect** in the top-right corner.

---

## Step 3: Run Setup & Training Cells in Colab

Create four code cells in your Colab notebook and run them in order.

### Cell 1: Verify GPU & Mount Google Drive
```python
from google.colab import drive
import torch

drive.mount('/content/drive')

assert torch.cuda.is_available(), "GPU not detected! Go to Runtime -> Change runtime type -> T4 GPU."
print(f"Connected GPU: {torch.cuda.get_device_name(0)}")
```

### Cell 2: Extract Dataset to Local SSD & Clone GitHub Repo
> **Why unzip to `/content/`?** Reading thousands of `.npy` files directly from Google Drive is throttled over the network. Extracting them to Colab's local NVMe disk (`/content/asl_data`) lets `FeatureDataset` preload everything into RAM in seconds.

```bash
%%bash
mkdir -p /content/asl_data
mkdir -p /content/drive/MyDrive/ASL_Training/checkpoints

# 1. Extract dataset cache & splits to fast local disk
unzip -q /content/drive/MyDrive/ASL_Training/asl_data.zip -d /content/asl_data

# 2. Shallow-clone your public GitHub repository into /content/repo
rm -rf /content/repo
git clone --depth 1 https://github.com/anilripla/TTAI.SignLanguage.SignToWord /content/repo

echo "Dataset extraction and repository clone complete!"
```

### Cell 3: Configure Paths & `PYTHONPATH` for the Deep Model Folder
This verifies that your dataset and `TTAI.SignLanguage.SignToWord.Model` directory exist and sets the environment variables expected by `config.py` and `train.training_run`:

```python
import os
from pathlib import Path

# Auto-detect if asl_data.zip extracted into a nested folder
data_root = Path("/content/asl_data")
if not (data_root / "processed_cache").exists():
    nested = [p for p in data_root.iterdir() if p.is_dir()]
    if nested:
        data_root = nested[0]

# Deep-seated Python model directory inside the cloned repository
model_proj_root = Path(
    "/content/repo/src/TTAI.SignLanguage.SignToWord/TTAI.SignLanguage.SignToWord.Model"
)

assert (data_root / "processed_cache").exists(), f"Missing processed_cache in {data_root}"
assert (data_root / "splits" / "train.csv").exists(), f"Missing splits/train.csv in {data_root}"
assert (model_proj_root / "train" / "training_run.py").exists(), f"Missing train/training_run.py in {model_proj_root}"

os.environ["ASL_DATA_DIR"] = str(data_root)
os.environ["ASL_CHECKPOINT_DIR"] = "/content/drive/MyDrive/ASL_Training/checkpoints"
os.environ["PYTHONPATH"] = str(model_proj_root)

print(f"ASL_DATA_DIR       = {os.environ['ASL_DATA_DIR']}")
print(f"ASL_CHECKPOINT_DIR = {os.environ['ASL_CHECKPOINT_DIR']}")
print(f"PYTHONPATH         = {os.environ['PYTHONPATH']}")
```

### Cell 4: Start (or Resume) Training
```bash
%cd /content/repo/src/TTAI.SignLanguage.SignToWord/TTAI.SignLanguage.SignToWord.Model
!PYTHONUNBUFFERED=1 python -u -m train.training_run
```
*(The `-u` flag forces unbuffered console output so every epoch prints live in Colab as it finishes.)*

---

## Step 4: Pulling Code Updates, Handling Disconnects & Outputs

* **Pulling new commits from GitHub:** If you push code changes while your Colab runtime is still active, you do not need to re-extract `asl_data.zip`. Just run:
  ```bash
  !git -C /content/repo pull
  ```
  and re-run **Cell 4**.
* **If Colab disconnects mid-training:** Reconnect the GPU runtime and re-run **Cells 1, 2, 3, and 4**. Because `ASL_CHECKPOINT_DIR` points to Google Drive, `train.training_run` automatically detects `last_sign_model.pth` and resumes at the exact epoch where it stopped.
* **When training finishes:** Your outputs are saved directly in Google Drive under `MyDrive/ASL_Training/checkpoints/`:
  * **`best_sign_model.pth`** — Model weights with the highest validation Top-1 accuracy (use this for test evaluation and ONNX/TorchScript mobile export).
  * **`last_sign_model.pth`** — Final epoch checkpoint.
  * **`label_map.json`** — Gloss-to-index dictionary needed to decode predictions.

# Benchmark

Paste and run this in a Colab cell right after your training finishes.

```python
import json
import os
import sys
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

model_proj_root = "/content/repo/src/TTAI.SignLanguage.SignToWord/TTAI.SignLanguage.SignToWord.Model"
if model_proj_root not in sys.path:
    sys.path.insert(0, model_proj_root)

from configuration.config import SLConfig
from feature.feature_dataset import FeatureDataset
from train.model import SLNeuralNetwork
from train.training_run import compute_topk_accuracy, configure_hardware

cfg = SLConfig()
checkpoint_dir = os.getenv("ASL_CHECKPOINT_DIR", "/content/drive/MyDrive/ASL_Training/checkpoints")
best_ckpt_path = os.path.join(checkpoint_dir, "best_sign_model.pth")
label_map_path = os.path.join(checkpoint_dir, "label_map.json")

with open(label_map_path, "r", encoding="utf-8") as f:
    label_to_idx = json.load(f)
idx_to_label = {idx: label for label, idx in label_to_idx.items()}

# 1. Load and filter test.csv to match training vocabulary
test_df = pd.read_csv(cfg.SPLITS_DIR / "test.csv")
test_df = test_df.dropna(subset=[cfg.VIDEO_COL, cfg.LABEL_COL]).copy()
test_df[cfg.LABEL_COL] = test_df[cfg.LABEL_COL].astype(str).str.strip()
test_df = test_df[test_df[cfg.LABEL_COL].isin(label_to_idx)].reset_index(drop=True)

test_dataset = FeatureDataset(
    df=test_df,
    label_to_idx=label_to_idx,
    config=cfg,
    is_train=False,
    preload=True,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
hw = configure_hardware(device, is_preloaded=True)
loader_kwargs = {"prefetch_factor": 2} if hw["num_workers"] > 0 else {}

test_loader = DataLoader(
    test_dataset,
    batch_size=128 if device.type == "cuda" else cfg.BATCH_SIZE,
    shuffle=False,
    num_workers=hw["num_workers"],
    pin_memory=hw["pin_memory"],
    **loader_kwargs,
)

# 2. Rebuild model and load best checkpoint weights
model = SLNeuralNetwork(
    in_features=cfg.IN_FEATURES,
    num_classes=len(label_to_idx),
    hidden_dim=cfg.HIDDEN_DIM,
    dropout=0.2,
).to(device)

ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

# 3. Evaluate on held-out test set
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
use_bf16 = (device.type == "cuda") and torch.cuda.is_bf16_supported()
amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

total_loss = 0.0
top1_correct = 0.0
top5_correct = 0.0
total_samples = 0

with torch.no_grad():
    for x, y in tqdm(test_loader, desc="Evaluating Test Split"):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits = model(x)
            loss = criterion(logits, y)

        bs = x.size(0)
        total_loss += loss.item() * bs
        c1, c5 = compute_topk_accuracy(logits, y, topk=(1, 5))
        top1_correct += c1
        top5_correct += c5
        total_samples += bs

test_loss = total_loss / total_samples
test_top1 = (top1_correct / total_samples) * 100.0
test_top5 = (top5_correct / total_samples) * 100.0

print(f"\n=== Held-Out Test Set Results ({total_samples} videos, {len(label_to_idx)} classes) ===")
print(f"Checkpoint Epoch : {ckpt.get('epoch', 'N/A')} (Val Top-1: {ckpt.get('best_val_top1', 0.0):.2f}%)")
print(f"Test Loss        : {test_loss:.4f}")
print(f"Test Top-1 Acc   : {test_top1:.2f}%")
print(f"Test Top-5 Acc   : {test_top5:.2f}%")
```

The official benchmark scores for this model is as follows

```bash
=== Held-Out Test Set Results (32941 videos, 2731 classes) ===
Checkpoint Epoch : 60 (Val Top-1: 81.37%)
Test Loss        : 2.2296
Test Top-1 Acc   : 75.48%
Test Top-5 Acc   : 93.17%
```