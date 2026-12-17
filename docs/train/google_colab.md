---
title: Training on Google Colab
description: This section will provide instructions on training on Google Colab
parent: Train
nav_order: 1
---

# Training Your Sign Language Model on Google Colab

This guide walks through uploading your preprocessed `.npy` landmark cache to Google Drive, configuring a free GPU runtime in Google Colab, and running `train.py` with automatic checkpointing so your progress is never lost if a session disconnects.

---

## Step 1: Prepare Your Files Locally

Because `train.py` trains directly on your extracted landmark arrays, you **do not** need to upload raw `.mp4` videos or MediaPipe `.task` files.

### 1. Zip Your Preprocessed Dataset

On your local PC (inside `D:\ASL_Citizen` or your `DATA_DIR`), select only these two folders and compress them into a single file named **`asl_data.zip`**:

* `processed_cache/` (contains all `{video_stem}.npy` files)

* `splits/` (contains `train.csv` and `val.csv`)

### 2. Zip Your Python Project

Compress your code folders into a single file named **`asl_project.zip`** keeping this exact directory structure:

```text
asl_project/
├── configuration/
│   ├── __init__.py      # (empty file)
│   └── config.py
├── feature/
│   ├── __init__.py      # (empty file)
│   └── feature_dataset.py
└── train/
    ├── __init__.py      # (empty file)
    ├── model.py
    └── train.py
```

### 3. Upload Both ZIPs to Google Drive

1. Open [Google Drive](https://google.com).

2. Create a folder named **`ASL_Training`**.

3. Upload **`asl_data.zip`** and **`asl_project.zip`** into `MyDrive/ASL_Training/`.

---

## Step 2: Configure Your Google Colab GPU Runtime

1. Open [Google Colab](https://google.com) and click **New notebook**.

2. In the top menu, go to **Runtime → Change runtime type**.

3. Under **Hardware accelerator**, select **T4 GPU** (or **L4 / A100 GPU** if you have Colab Pro).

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

### Cell 2: Extract Code & Dataset to Colab's Local SSD
> **Why unzip to `/content/`?** Reading thousands of `.npy` files directly from Google Drive is throttled over the network. Extracting them to Colab's local NVMe disk (`/content/asl_data`) lets `FeatureDataset` preload everything into RAM in seconds.

```bash
%%bash
mkdir -p /content/asl_data
mkdir -p /content/asl_project
mkdir -p /content/drive/MyDrive/ASL_Training/checkpoints

# Extract dataset cache & splits to fast local disk
unzip -q /content/drive/MyDrive/ASL_Training/asl_data.zip -d /content/asl_data

# Extract Python project code
unzip -q /content/drive/MyDrive/ASL_Training/asl_project.zip -d /content/asl_project

echo "Extraction complete!"
ls -lh /content/asl_data
```

### Cell 3: Verify Folder Paths
Run a quick check to confirm `processed_cache`, `splits`, and your Python modules landed in the expected paths (in case your ZIP created an extra nested folder):

```python
import os
from pathlib import Path

# Auto-detect if zip extracted into a nested folder
data_root = Path("/content/asl_data")
if not (data_root / "processed_cache").exists():
    nested = [p for p in data_root.iterdir() if p.is_dir()]
    if nested:
        data_root = nested[0]

proj_root = Path("/content/asl_project")
if not (proj_root / "train").exists():
    nested = [p for p in proj_root.iterdir() if p.is_dir()]
    if nested:
        proj_root = nested[0]

assert (data_root / "processed_cache").exists(), f"Missing processed_cache in {data_root}"
assert (data_root / "splits" / "train.csv").exists(), f"Missing splits/train.csv in {data_root}"
assert (proj_root / "train" / "train.py").exists(), f"Missing train/train.py in {proj_root}"

os.environ["ASL_DATA_DIR"] = str(data_root)
os.environ["ASL_CHECKPOINT_DIR"] = "/content/drive/MyDrive/ASL_Training/checkpoints"

print(f"ASL_DATA_DIR       = {os.environ['ASL_DATA_DIR']}")
print(f"ASL_CHECKPOINT_DIR = {os.environ['ASL_CHECKPOINT_DIR']}")
print(f"Project Root       = {proj_root}")
```

### Cell 4: Start (or Resume) Training
```bash
%%bash
cd /content/asl_project
# If asl_project.zip had an inner folder, cd into it automatically:
[ -d "asl_project/train" ] && cd asl_project

python -m train.train
```

---

## Step 4: Handling Colab Disconnects & Downloading Your Model

* **If Colab disconnects mid-training:** Simply reconnect the GPU runtime, re-run **Cells 1, 2, 3, and 4**. Because `ASL_CHECKPOINT_DIR` points to Google Drive, `train.py` will automatically detect `last_sign_model.pth` and resume at the exact epoch where it stopped.

* **When training finishes:** Your trained weights and class mapping are already saved safely in Google Drive under `MyDrive/ASL_Training/checkpoints/`:

  * **`best_sign_model.pth`** — Model checkpoint with the highest validation Top-1 accuracy (use this for inference and ONNX/TorchScript export).

  * **`last_sign_model.pth`** — Final epoch checkpoint.
  
  * **`label_map.json`** — Gloss-to-index dictionary needed to decode predictions.