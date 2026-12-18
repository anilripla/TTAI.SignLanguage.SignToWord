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

# Exact constants matching updated training configuration
SEQ_LEN = 64
NUM_LANDMARKS = 49
POSE_UPPER = [0, 11, 12, 13, 14, 15, 16]
LH_START = 7
RH_START = 28
MAX_FRAME_WIDTH = 640
STRIDE_MULTIPLIER = 1.25
POSE_VISIBILITY_THRESH = 0.35

# Standard 21-point MediaPipe Hand skeleton parent-to-child connections (20 bones per hand)
HAND_BONE_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),         # Thumb: wrist -> CMC -> MCP -> IP -> TIP
    (0, 5), (5, 6), (6, 7), (7, 8),         # Index: wrist -> MCP -> PIP -> DIP -> TIP
    (0, 9), (9, 10), (10, 11), (11, 12),    # Middle: wrist -> MCP -> PIP -> DIP -> TIP
    (0, 13), (13, 14), (14, 15), (15, 16),  # Ring: wrist -> MCP -> PIP -> DIP -> TIP
    (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky: wrist -> MCP -> PIP -> DIP -> TIP
)
HAND_BONE_PARENTS = np.array([p for p, _ in HAND_BONE_PAIRS], dtype=np.int64)
HAND_BONE_CHILDREN = np.array([c for _, c in HAND_BONE_PAIRS], dtype=np.int64)

MEDIAPIPE_MODEL_URLS = {
    "pose_landmarker_full.task": (
        "https://googleapis.com"
        "pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"
    ),
    "hand_landmarker.task": (
        "https://googleapis.com"
        "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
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
