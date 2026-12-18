# Sign Language to Word

An open-weights PyTorch, TorchScript, and ONNX model (`SLNeuralNetwork`) for isolated American Sign Language (ASL) word recognition across **2,731 glosses**, trained on MediaPipe upper-body pose and hand landmarks.

---

## 📦 Release Contents

| File | Description |
| :--- | :--- |
| `best_sign_model.pth` | PyTorch weights-only checkpoint (`state_dict`). Requires `model.py`. |
| `sign_model.pt` | Standalone TorchScript model for deployment without `model.py`. |
| `sign_model.onnx` | Standalone ONNX model for cross-platform / mobile inference (ONNX Runtime). |
| `model.py` | Standalone PyTorch architecture definition (`SLNeuralNetwork`). |
| `predict.py` | End-to-end inference script (raw video -> landmarks -> `(1, 64, 567)` tensor -> Top-K predictions). |
| `label_map.json` | Mapping between class indices (`0`–`2730`) and ASL gloss labels. |
| `requirements.txt` | Minimal Python dependencies required for inference (`opencv-python-headless` included). |

---

## ⚙️ Setup & Installation

### 1. Install Python Dependencies
```bash
pip install -r requirements.txt
```

### 2. MediaPipe Task Models
`predict.py` uses Google's MediaPipe Tasks API (`pose_landmarker_full.task` and `hand_landmarker.task`) to extract upper-body and hand landmarks. **Both model files are automatically downloaded on your first run**—no manual download is required.

---

## 🚀 Quickstart Inference

> **Note on Video Input:** Replace `"sample_sign.mp4"` in the examples below with the filename (if it is in the same folder) or the full file path (e.g., `"C:/videos/hello.mp4"` or `"/home/user/videos/hello.mp4"`) of your `.mp4` or `.mov` video clip.

### Option A: End-to-End Video Prediction (PyTorch)
Run `predict.py` directly on your sign video clip:

```python
from predict import predict_sign

# Replace "sample_sign.mp4" with the filename or full path to your .mp4 video
results = predict_sign(
    video_path="sample_sign.mp4",
    checkpoint_path="best_sign_model.pth",
    label_map_path="label_map.json",
    pose_model_path="pose_landmarker_full.task",
    hand_model_path="hand_landmarker.task",
    top_k=5,
)

for rank, (gloss, confidence) in enumerate(results, start=1):
    print(f"{rank}. {gloss}: {confidence:.2%}")
```

### Option B: TorchScript Inference (`sign_model.pt`)
Use the exported TorchScript model without importing `model.py`:

```python
import torch
from predict import extract_keypoints_from_video, compute_features

# Replace "sample_sign.mp4" with the filename or full path to your .mp4 video
kp = extract_keypoints_from_video("sample_sign.mp4", "pose_landmarker_full.task", "hand_landmarker.task")
features = compute_features(kp)  # (64, 567)
tensor_in = torch.from_numpy(features).unsqueeze(0)  # (1, 64, 567)

model = torch.jit.load("sign_model.pt", map_location="cpu")
model.eval()

with torch.no_grad():
    logits = model(tensor_in)  # (1, 2731)
    probs = torch.softmax(logits, dim=-1)
```

### Option C: ONNX Runtime Inference (`sign_model.onnx`)
Deploy across platforms without PyTorch installed (`pip install onnxruntime`):

```python
import numpy as np
import onnxruntime as ort
from predict import extract_keypoints_from_video, compute_features

# Replace "sample_sign.mp4" with the filename or full path to your .mp4 video
kp = extract_keypoints_from_video("sample_sign.mp4", "pose_landmarker_full.task", "hand_landmarker.task")
features = compute_features(kp)[np.newaxis, ...].astype(np.float32)  # (1, 64, 567)

session = ort.InferenceSession("sign_model.onnx", providers=["CPUExecutionProvider"])
input_name = session.get_inputs().name
logits = session.run(None, {input_name: features})  # (1, 2731)
```

---

## 🧠 Model & Input Specification

* **Architecture:** `SLNeuralNetwork` — Depthwise-separable dilated 1D Convolutions (`hidden_dim=384`) with masked Squeeze-and-Excitation (SE) channel attention and Multi-Head Attention Temporal Pooling.
* **Input Shape:** `(Batch, 64, 567)` (`float32`)
* **Output Shape:** `(Batch, 2731)` (`float32` unnormalized logits)

### Feature Vector Breakdown (`567` features per frame)
Each video is strided and valid-resampled to **64 frames** across **49 MediaPipe landmarks**:

1. **Landmarks `0–6`:** 7 Upper-Body Pose keypoints (Nose, Left/Right Shoulders, Elbows, Wrists; visibility threshold `>= 0.35`).
2. **Landmarks `7–27`:** 21 Left-Hand keypoints.
3. **Landmarks `28–48`:** 21 Right-Hand keypoints.

Per frame, those 49 points are expanded into **567 channels**:

* **`0–440` (441 dims):** Nose-centered, shoulder-width-scaled `(x, y, z)` coordinates, frame-to-frame velocity, and acceleration for all 49 landmarks (`49 × 3 × 3`).
* **`441–566` (126 dims):** Wrist-centered `(x, y, z)` hand-shape coordinates for both hands (`42 × 3`); hand position relative to the body remains in the first feature group.

Training and prediction must use the same preprocessing. Models trained before body-relative normalization was added must be retrained and re-exported before using these updated inference features.

---

## 📄 License & Citation

* **Model Weights & Code:** Released under the [MIT License](https://mit-license.org) *(update if using Apache-2.0 or CC-BY-4.0)*.
* **Training Data Attribution:** Trained on the [ASL Citizen Dataset](https://microsoft.com) (Desai et al.). Please adhere to the dataset's terms of use when redistributing or building upon these weights.