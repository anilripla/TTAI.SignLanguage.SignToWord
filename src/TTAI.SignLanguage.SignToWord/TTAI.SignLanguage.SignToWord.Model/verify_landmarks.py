import argparse
from pathlib import Path
import cv2
import numpy as np

from config import ASLConfig, Landmark
from extractor import KeypointExtractor

# Hand skeleton edges (indices 0..20 relative to hand start)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (0, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (0, 13), (13, 14), (14, 15), (15, 16), # Ring
    (0, 17), (17, 18), (18, 19), (19, 20), # Pinky
    (5, 9), (9, 13), (13, 17),             # Palm
]

# Pose skeleton edges (indices 0..6 in your 49-landmark layout)
POSE_CONNECTIONS = [
    (Landmark.NOSE, Landmark.L_SHOULDER),
    (Landmark.NOSE, Landmark.R_SHOULDER),
    (Landmark.L_SHOULDER, Landmark.R_SHOULDER),
    (Landmark.L_SHOULDER, Landmark.L_ELBOW),
    (Landmark.L_ELBOW, Landmark.L_WRIST),
    (Landmark.R_SHOULDER, Landmark.R_ELBOW),
    (Landmark.R_ELBOW, Landmark.R_WRIST),
]


def check_handedness_consistency(seq: np.ndarray) -> None:
    """
    Compares extracted LH_WRIST / RH_WRIST against Pose L_WRIST / R_WRIST.
    Pose anatomical Left/Right is never mirrored by camera orientation, making it
    a reliable ground-truth anchor to verify your hand label flip.
    """
    pose_lw = seq[:, Landmark.L_WRIST, :2]
    pose_rw = seq[:, Landmark.R_WRIST, :2]
    hand_lw = seq[:, Landmark.LH_WRIST, :2]
    hand_rw = seq[:, Landmark.RH_WRIST, :2]

    lh_active = np.any(seq[:, 7:28] != 0.0, axis=(1, 2))
    rh_active = np.any(seq[:, 28:49] != 0.0, axis=(1, 2))

    # Motion energy (frame-to-frame L2 displacement)
    lh_motion = np.linalg.norm(np.diff(seq[:, 7:28, :2], axis=0), axis=-1).mean()
    rh_motion = np.linalg.norm(np.diff(seq[:, 28:49, :2], axis=0), axis=-1).mean()

    print("\n=== Landmark & Handedness Diagnostics ===")
    print(f"Output shape: {seq.shape} (expected: (64, 49, 3))")
    print(f"Frames with Left Hand  (7..27)  detected: {lh_active.sum()}/{len(seq)} | Mean motion: {lh_motion:.4f}")
    print(f"Frames with Right Hand (28..48) detected: {rh_active.sum()}/{len(seq)} | Mean motion: {rh_motion:.4f}")

    # Check spatial proximity between Pose wrists and Hand wrists on frames where both exist
    both_left = lh_active & np.any(pose_lw != 0.0, axis=-1)
    if np.any(both_left):
        dist_same = np.linalg.norm(hand_lw[both_left] - pose_lw[both_left], axis=-1).mean()
        dist_swap = np.linalg.norm(hand_lw[both_left] - pose_rw[both_left], axis=-1).mean()
        status = "OK (Aligned)" if dist_same < dist_swap else "WARNING: SWAPPED!"
        print(f"LH_WRIST -> Pose L_WRIST dist: {dist_same:.4f} vs R_WRIST dist: {dist_swap:.4f} [{status}]")

    both_right = rh_active & np.any(pose_rw != 0.0, axis=-1)
    if np.any(both_right):
        dist_same = np.linalg.norm(hand_rw[both_right] - pose_rw[both_right], axis=-1).mean()
        dist_swap = np.linalg.norm(hand_rw[both_right] - pose_lw[both_right], axis=-1).mean()
        status = "OK (Aligned)" if dist_same < dist_swap else "WARNING: SWAPPED!"
        print(f"RH_WRIST -> Pose R_WRIST dist: {dist_same:.4f} vs L_WRIST dist: {dist_swap:.4f} [{status}]")


def render_verification_video(video_path: Path, seq: np.ndarray, out_path: Path) -> None:
    """Renders resampled 64-frame landmarks onto sampled source frames."""
    cap = cv2.VideoCapture(str(video_path))
    raw_frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        raw_frames.append(frame)
    cap.release()

    if not raw_frames:
        raise RuntimeError(f"No frames read from {video_path}")

    # Align source frames to the 64 resampled steps
    sample_idx = np.linspace(0, len(raw_frames) - 1, len(seq)).astype(int)
    h, w = raw_frames[0].shape[:2]
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (w, h))

    def to_px(pt):
        return (int(round(pt[0] * w)), int(round(pt[1] * h)))

    def is_valid(pt):
        return pt[0] > 0.0 or pt[1] > 0.0

    for step_i, frame_idx in enumerate(sample_idx):
        canvas = raw_frames[frame_idx].copy()
        kps = seq[step_i]  # (49, 3)

        # 1. Draw Pose (0..6) in Yellow
        for a, b in POSE_CONNECTIONS:
            if is_valid(kps[a]) and is_valid(kps[b]):
                cv2.line(canvas, to_px(kps[a]), to_px(kps[b]), (0, 255, 255), 2)
        for idx in range(7):
            if is_valid(kps[idx]):
                cv2.circle(canvas, to_px(kps[idx]), 5, (0, 255, 255), -1)

        # 2. Draw Anatomical Left Hand (7..27) in Blue
        for a, b in HAND_CONNECTIONS:
            pa, pb = kps[7 + a], kps[7 + b]
            if is_valid(pa) and is_valid(pb):
                cv2.line(canvas, to_px(pa), to_px(pb), (255, 140, 0), 2)
        for idx in range(7, 28):
            if is_valid(kps[idx]):
                cv2.circle(canvas, to_px(kps[idx]), 3, (255, 140, 0), -1)

        # 3. Draw Anatomical Right Hand (28..48) in Green
        for a, b in HAND_CONNECTIONS:
            pa, pb = kps[28 + a], kps[28 + b]
            if is_valid(pa) and is_valid(pb):
                cv2.line(canvas, to_px(pa), to_px(pb), (0, 220, 0), 2)
        for idx in range(28, 49):
            if is_valid(kps[idx]):
                cv2.circle(canvas, to_px(kps[idx]), 3, (0, 220, 0), -1)

        # Legend overlay
        cv2.putText(canvas, f"Step {step_i + 1}/{len(seq)}", (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(canvas, "BLUE = Anatomical Left (7-27)", (15, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 140, 0), 2)
        cv2.putText(canvas, "GREEN = Anatomical Right (28-48)", (15, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 0), 2)
        writer.write(canvas)

    writer.release()
    print(f"Saved annotated verification video to: {out_path.resolve()}\n")


def main():
    cfg = ASLConfig()

    # Automatically pick the first video in cfg.VIDEO_DIR, or replace with a specific path:
    # test_video = Path(r"D:\ASL_Citizen\videos\your_video.mp4")
    videos = sorted(cfg.VIDEO_DIR.glob("*.mp4"))
    if not videos:
        raise FileNotFoundError(f"No .mp4 files found in {cfg.VIDEO_DIR}")
    test_video = videos[0]

    print(f"Testing video: {test_video}")
    out_video = Path("verify_output.mp4")

    extractor = KeypointExtractor(cfg)
    seq = extractor.extract_from_video(test_video)

    check_handedness_consistency(seq)
    render_verification_video(test_video, seq, out_video)


if __name__ == "__main__":
    main()
