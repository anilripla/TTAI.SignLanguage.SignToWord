from __future__ import annotations

import json
from pathlib import Path
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import torch

from model import SLNeuralNetwork

# Exact constants matching training configuration
SEQ_LEN = 64
NUM_LANDMARKS = 49
POSE_UPPER = [0, 11, 12, 13, 14, 15, 16]
LH_START = 7
RH_START = 28
MAX_FRAME_WIDTH = 640
STRIDE_MULTIPLIER = 1.25
POSE_VISIBILITY_THRESH = 0.35

MEDIAPIPE_MODEL_URLS = {
    "pose_landmarker_full.task": (
        "https://googleapis.com"
        "pose_landmarker_full/float16/latest/pose_landmarker_full.task"
    ),
    "hand_landmarker.task": (
        "https://googleapis.com"
        "hand_landmarker/float16/latest/hand_landmarker.task"
    ),
}


def ensure_mediapipe_models(pose_model_path: str | Path, hand_model_path: str | Path) -> None:
    """Downloads official MediaPipe .task models automatically if not already present on disk."""
    for model_path in (Path(pose_model_path), Path(hand_model_path)):
        if model_path.exists() and model_path.stat().st_size > 1_000_000:
            continue

        url = MEDIAPIPE_MODEL_URLS.get(model_path.name)
        if not url:
            raise FileNotFoundError(
                f"Missing required MediaPipe model: {model_path}. "
                f"Please download it manually from Google MediaPipe."
            )

        model_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = model_path.with_suffix(".tmp")
        print(f"Downloading {model_path.name} from Google MediaPipe...")
        try:
            urllib.request.urlretrieve(url, tmp_path)
            tmp_path.replace(model_path)
            print(f"Saved {model_path.name} ({model_path.stat().st_size / 1e6:.1f} MB).")
        except Exception as exc:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise RuntimeError(f"Failed to download {model_path.name} from {url}: {exc}") from exc


def extract_keypoints_from_video(
    video_path: str | Path,
    pose_model_path: str | Path = "pose_landmarker_full.task",
    hand_model_path: str | Path = "hand_landmarker.task",
) -> np.ndarray:
    """Extracts and resamples (64, 49, 3) landmarks from a raw video file."""
    ensure_mediapipe_models(pose_model_path, hand_model_path)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")

    raw_frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    total_frames = int(raw_frame_count) if raw_frame_count and not np.isnan(raw_frame_count) else 0
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0.0 or np.isnan(fps):
        fps = 30.0
    frame_step_ms = max(1, int(round(1000.0 / fps)))

    max_samples = max(1, int(SEQ_LEN * STRIDE_MULTIPLIER))
    stride = max(1, total_frames // max_samples) if total_frames > 0 else 1

    pose_options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(pose_model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    hand_options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(hand_model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    pose_lm = vision.PoseLandmarker.create_from_options(pose_options)
    hand_lm = vision.HandLandmarker.create_from_options(hand_options)

    frames_kp = []
    frame_idx = 0
    last_timestamp_ms = -1

    try:
        while True:
            if stride > 1 and (frame_idx % stride != 0):
                if not cap.grab():
                    break
                frame_idx += 1
                continue

            ret, frame = cap.read()
            if not ret:
                break

            h, w = frame.shape[:2]
            if w > MAX_FRAME_WIDTH:
                scale = MAX_FRAME_WIDTH / float(w)
                frame = cv2.resize(frame, (MAX_FRAME_WIDTH, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            timestamp_ms = max(last_timestamp_ms + 1, frame_idx * frame_step_ms)
            last_timestamp_ms = timestamp_ms

            pose_res = pose_lm.detect_for_video(mp_image, timestamp_ms)
            hand_res = hand_lm.detect_for_video(mp_image, timestamp_ms)

            # 7 Upper-Body Pose points
            pose = np.zeros((7, 3), dtype=np.float32)
            if pose_res.pose_landmarks:
                lms = pose_res.pose_landmarks[0]
                for out_idx, lm_idx in enumerate(POSE_UPPER):
                    lm = lms[lm_idx]
                    if (
                        (0.0 <= lm.x <= 1.0)
                        and (0.0 <= lm.y <= 1.0)
                        and getattr(lm, "visibility", 1.0) >= POSE_VISIBILITY_THRESH
                    ):
                        pose[out_idx] = (lm.x, lm.y, lm.z)

            # 21 Left-Hand + 21 Right-Hand points
            lh = np.zeros((21, 3), dtype=np.float32)
            rh = np.zeros((21, 3), dtype=np.float32)
            lh_set, rh_set = False, False

            if hand_res.hand_landmarks and hand_res.handedness:
                for hand_lms, handedness_list in zip(hand_res.hand_landmarks, hand_res.handedness):
                    label = handedness_list[0].category_name if handedness_list else ""
                    if label == "Left" and not lh_set:
                        target, lh_set = lh, True
                    elif label == "Right" and not rh_set:
                        target, rh_set = rh, True
                    elif not lh_set:
                        target, lh_set = lh, True
                    elif not rh_set:
                        target, rh_set = rh, True
                    else:
                        continue

                    for j, lm in enumerate(hand_lms):
                        if (0.0 <= lm.x <= 1.0) and (0.0 <= lm.y <= 1.0):
                            target[j] = (lm.x, lm.y, lm.z)

            frames_kp.append(np.concatenate([pose, lh, rh], axis=0))
            frame_idx += 1
    finally:
        cap.release()
        pose_lm.close()
        hand_lm.close()

    if not frames_kp:
        return np.zeros((SEQ_LEN, NUM_LANDMARKS, 3), dtype=np.float32)

    raw_kp = np.stack(frames_kp, axis=0)
    t = raw_kp.shape[0]
    if t == SEQ_LEN:
        return raw_kp.astype(np.float32)

    # Valid-aware resampling to SEQ_LEN (64) frames
    indices = np.linspace(0, t - 1, SEQ_LEN)
    idx_low = np.floor(indices).astype(np.int32)
    idx_high = np.ceil(indices).astype(np.int32)
    alpha = (indices - idx_low)[:, None, None].astype(np.float32)

    low_pts, high_pts = raw_kp[idx_low], raw_kp[idx_high]
    both_valid = np.any(low_pts != 0.0, axis=-1, keepdims=True) & np.any(high_pts != 0.0, axis=-1, keepdims=True)

    interp = (1.0 - alpha) * low_pts + alpha * high_pts
    nearest = np.where(alpha < 0.5, low_pts, high_pts)
    return np.where(both_valid, interp, nearest).astype(np.float32)


def _normalize_body_relative(kp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Center valid landmarks on the nose and scale by median shoulder width."""
    kp = kp.astype(np.float32, copy=False)
    valid = np.any(kp != 0.0, axis=-1)
    nose_valid = valid[:, 0]
    shoulders_valid = valid[:, 1] & valid[:, 2]
    anchor_valid = nose_valid | shoulders_valid

    if not np.any(anchor_valid):
        return kp.copy(), valid

    anchors = np.zeros((kp.shape[0], 3), dtype=np.float32)
    anchors[nose_valid] = kp[nose_valid, 0]
    shoulder_fallback = ~nose_valid & shoulders_valid
    anchors[shoulder_fallback] = (kp[shoulder_fallback, 1] + kp[shoulder_fallback, 2]) * np.float32(0.5)
    anchors[~anchor_valid] = np.median(anchors[anchor_valid], axis=0)

    shoulder_widths = np.linalg.norm(kp[shoulders_valid, 1] - kp[shoulders_valid, 2], axis=-1)
    scale = np.median(shoulder_widths) if shoulder_widths.size else np.float32(1.0)
    scale = max(float(scale), 1e-6)

    normalized = np.zeros_like(kp)
    normalized[valid] = ((kp - anchors[:, None, :]) / scale)[valid]
    return normalized, valid


def compute_features(kp: np.ndarray) -> np.ndarray:
    """Converts keypoints into body-relative position, motion, and wrist-relative features."""
    kp, valid_p = _normalize_body_relative(kp)
    T = kp.shape[0]
    valid_p = valid_p[..., None]

    vel = np.zeros_like(kp)
    if T > 1:
        vel[1:] = (kp[1:] - kp[:-1]) * (valid_p[1:] & valid_p[:-1])

    acc = np.zeros_like(kp)
    if T > 2:
        acc[2:] = (vel[2:] - vel[1:-1]) * (valid_p[2:] & valid_p[1:-1] & valid_p[:-2])

    global_features = np.concatenate([kp, vel, acc], axis=-1).reshape(T, -1)

    lh = kp[:, LH_START : LH_START + 21, :]
    rh = kp[:, RH_START : RH_START + 21, :]

    lh_valid = valid_p[:, LH_START : LH_START + 21, :]
    rh_valid = valid_p[:, RH_START : RH_START + 21, :]
    lh_valid = lh_valid & lh_valid[:, 0:1, :]
    rh_valid = rh_valid & rh_valid[:, 0:1, :]

    lh_local = np.where(lh_valid, lh - lh[:, 0:1, :], np.float32(0.0))
    rh_local = np.where(rh_valid, rh - rh[:, 0:1, :], np.float32(0.0))

    local_hand_features = np.concatenate([lh_local, rh_local], axis=1).reshape(T, -1)
    return np.concatenate([global_features, local_hand_features], axis=-1)


def predict_sign(
    video_path: str | Path,
    checkpoint_path: str | Path = "best_sign_model.pth",
    label_map_path: str | Path = "label_map.json",
    pose_model_path: str | Path = "pose_landmarker_full.task",
    hand_model_path: str | Path = "hand_landmarker.task",
    top_k: int = 5,
) -> list[tuple[str, float]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(label_map_path, "r", encoding="utf-8") as f:
        raw_map = json.load(f)
    first_val = next(iter(raw_map.values()))
    idx_to_label = (
        {int(k): v for k, v in raw_map.items()}
        if isinstance(first_val, str)
        else {int(v): k for k, v in raw_map.items()}
    )

    model = SLNeuralNetwork(num_classes=len(idx_to_label)).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.eval()

    kp = extract_keypoints_from_video(video_path, pose_model_path, hand_model_path)
    features = compute_features(kp)  # (64, 567)
    tensor_in = torch.from_numpy(features).unsqueeze(0).to(device)  # (1, 64, 567)

    with torch.no_grad():
        probs = torch.softmax(model(tensor_in), dim=-1)[0]
        top_probs, top_indices = torch.topk(probs, k=min(top_k, len(idx_to_label)))

    return [(idx_to_label[int(idx)], float(prob)) for idx, prob in zip(top_indices, top_probs)]


if __name__ == "__main__":
    results = predict_sign("sample_sign.mp4")
    for rank, (gloss, conf) in enumerate(results, start=1):
        print(f"{rank}. {gloss}: {conf:.2%}")
