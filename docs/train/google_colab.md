---
title: Training on Google Colab
description: This section will provide instructions on training on Google Colab
parent: Train
nav_order: 1
---

# Training Your Sign Language Model on Google Colab (GitHub Workflow)

This guide walks through uploading preprocessed `.npy` landmark cache to Google Drive, cloning the ``TTSignToWord`` GitHub repository directly into Google Colab, and running `train.py` from the model folder with automatic checkpointing.

---

## Step 1: Prepare & Upload the Dataset Cache

Because `train.py` trains directly on extracted landmark arrays, you **do not** need to upload raw `.mp4` videos or MediaPipe `.task` files.

### 1. Zip Preprocessed Dataset
On a local PC (inside `D:\ASL_Citizen` or your `DATA_DIR`), select only these two folders and compress them into a single file named **`asl_data.zip`**:
* `processed_cache/` (contains all `{video_stem}.npy` files)
* `splits/` (contains `train.csv` and `val.csv`)

Make sure asl_data.zip doesn't contain a top-level ``asl_data/`` folder inside it. If it does, unzipping it into /content/asl_data will create a nested ``/content/asl_data/asl_data/`` directory. Also check for additional ``processed_cache/`` and ``splits/`` folders to prevent nested folders.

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
This verifies that your dataset and `TTAI.SignLanguage.SignToWord.Model` directory exist and sets the environment variables expected by `config.py` and `train.py`:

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
assert (model_proj_root / "train" / "train.py").exists(), f"Missing train/train.py in {model_proj_root}"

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
!PYTHONUNBUFFERED=1 python -u -m train.train
```
*(The `-u` flag forces unbuffered console output so every epoch prints live in Colab as it finishes.)*

---

## Step 4: Pulling Code Updates, Handling Disconnects & Outputs

* **Pulling new commits from GitHub:** If you push code changes while your Colab runtime is still active, you do not need to re-extract `asl_data.zip`. Just run:
  ```bash
  !git -C /content/repo pull
  ```
  and re-run **Cell 4**.
* **If Colab disconnects mid-training:** Reconnect the GPU runtime and re-run **Cells 1, 2, 3, and 4**. Because `ASL_CHECKPOINT_DIR` points to Google Drive, `train.py` automatically detects `last_sign_model.pth` and resumes at the exact epoch where it stopped.
* **When training finishes:** Your outputs are saved directly in Google Drive under `MyDrive/ASL_Training/checkpoints/`:
  * **`best_sign_model.pth`** — Model weights with the highest validation Top-1 accuracy (use this for test evaluation and ONNX/TorchScript mobile export).
  * **`last_sign_model.pth`** — Final epoch checkpoint.
  * **`label_map.json`** — Gloss-to-index dictionary needed to decode predictions.