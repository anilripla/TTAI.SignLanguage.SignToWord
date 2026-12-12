import os
import argparse
import atexit
import contextlib
import logging
import warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm

# Silence C++ INFO/WARNING logs & prevent thread oversubscription across worker processes
os.environ["GLOG_minloglevel"] = "3"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["ABSL_MIN_LOG_LEVEL"] = "3"
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"
os.environ["OPENCV_FFMPEG_LOGLEVEL"] = "16"  # AV_LOG_ERROR: hide warnings/info, keep real errors
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

warnings.filterwarnings("ignore", category=UserWarning, module="google.protobuf")
logging.getLogger("absl").setLevel(logging.ERROR)
logging.getLogger("mediapipe").setLevel(logging.ERROR)

import cv2
cv2.setNumThreads(0)

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import pandas as pd

from config import ASLConfig, Landmark

# Module-level worker state (initialized once per CPU worker process)
_WORKER_POSE = None
_WORKER_HAND = None
_WORKER_CFG = None
_VIDEO_COUNTER = 0

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


@contextlib.contextmanager
def _mute_cpp_info_logs():
    """Suppresses C++ TFLite/XNNPACK/Abseil stderr chatter while leaving Python exceptions intact."""
    devnull = os.open(os.devnull, os.O_WRONLY)
    old_stderr = os.dup(2)
    try:
        os.dup2(devnull, 2)
        yield
    finally:
        os.dup2(old_stderr, 2)
        os.close(devnull)
        os.close(old_stderr)


def _init_worker(cfg: ASLConfig):
    """Initializes MediaPipe VIDEO landmarkers once per worker process and registers cleanup."""
    global _WORKER_POSE, _WORKER_HAND, _WORKER_CFG, _VIDEO_COUNTER
    cv2.setNumThreads(0)
    _WORKER_CFG = cfg
    _VIDEO_COUNTER = 0

    with _mute_cpp_info_logs():
        pose_options = vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(cfg.POSE_MODEL_PATH)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        hand_options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(cfg.HAND_MODEL_PATH)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        _WORKER_POSE = vision.PoseLandmarker.create_from_options(pose_options)
        _WORKER_HAND = vision.HandLandmarker.create_from_options(hand_options)

    def _cleanup():
        with _mute_cpp_info_logs():
            if _WORKER_POSE is not None:
                _WORKER_POSE.close()
            if _WORKER_HAND is not None:
                _WORKER_HAND.close()

    atexit.register(_cleanup)


def _extract_frames_with_landmarkers(
    video_path: Path,
    pose_landmarker: vision.PoseLandmarker,
    hand_landmarker: vision.HandLandmarker,
    cfg: ASLConfig,
    base_timestamp_ms: int = 0,
) -> np.ndarray:
    """Fast VIDEO-mode extraction loop aligned with Mobile LIVE_STREAM inference."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    max_samples = int(cfg.SEQ_LEN * getattr(cfg, "STRIDE_MULTIPLIER", 1.25))
    stride = max(1, total_frames // max_samples) if total_frames > 0 else 1

    frames_kp = []
    pose_upper = cfg.POSE_UPPER
    vis_thresh = getattr(cfg, "POSE_VISIBILITY_THRESH", 0.35)
    max_w = getattr(cfg, "MAX_FRAME_WIDTH", 640)
    frame_idx = 0

    try:
        with _mute_cpp_info_logs():
            while True:
                if stride > 1 and (frame_idx % stride != 0):
                    if not cap.grab():
                        break
                    frame_idx += 1
                    continue

                ret, frame = cap.read()
                if not ret:
                    break

                # Aspect-preserving downscale matches mobile camera resolution & normalized [0, 1] space
                h, w = frame.shape[:2]
                if w > max_w:
                    scale = max_w / float(w)
                    frame = cv2.resize(frame, (max_w, int(h * scale)), interpolation=cv2.INTER_AREA)

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

                timestamp_ms = base_timestamp_ms + (frame_idx * 33)
                pose_res = pose_landmarker.detect_for_video(mp_image, timestamp_ms)
                hand_res = hand_landmarker.detect_for_video(mp_image, timestamp_ms)

                # Extract the 7 Upper Body Pose points
                pose = np.zeros((7, 3), dtype=np.float32)
                if pose_res.pose_landmarks:
                    lms = pose_res.pose_landmarks[0]
                    for out_idx, lm_idx in enumerate(pose_upper):
                        lm = lms[lm_idx]
                        if (0.0 <= lm.x <= 1.0) and (0.0 <= lm.y <= 1.0) and getattr(lm, "visibility", 1.0) >= vis_thresh:
                            pose[out_idx] = (lm.x, lm.y, lm.z)

                # Extract Left Hand (21) and Right Hand (21)
                lh = np.zeros((21, 3), dtype=np.float32)
                rh = np.zeros((21, 3), dtype=np.float32)

                if hand_res.hand_landmarks and hand_res.handedness:
                    for hand_lms, handedness_list in zip(hand_res.hand_landmarks, hand_res.handedness):
                        label = handedness_list[0].category_name
                        target = lh if label == "Left" else (rh if label == "Right" else None)
                        if target is not None:
                            for j, lm in enumerate(hand_lms):
                                if (0.0 <= lm.x <= 1.0) and (0.0 <= lm.y <= 1.0):
                                    target[j] = (lm.x, lm.y, lm.z)

                frames_kp.append(np.concatenate([pose, lh, rh], axis=0))
                frame_idx += 1
    finally:
        cap.release()

    if not frames_kp:
        return np.zeros((0, cfg.NUM_LANDMARKS, 3), dtype=np.float32)

    return np.stack(frames_kp, axis=0)


def _worker_process_video(video_filename: str) -> tuple[str, bool, str | None]:
    """Processes a single video and returns (filename, success, error_message)."""
    global _VIDEO_COUNTER
    stem = Path(video_filename).stem
    out_path = _WORKER_CFG.CACHE_DIR / f"{stem}.npy"
    vid_path = _WORKER_CFG.VIDEO_DIR / video_filename

    if not vid_path.exists():
        return (video_filename, False, f"Missing video file: {vid_path}")

    try:
        _VIDEO_COUNTER += 1
        raw_kp = _extract_frames_with_landmarkers(
            vid_path,
            _WORKER_POSE,
            _WORKER_HAND,
            _WORKER_CFG,
            base_timestamp_ms=_VIDEO_COUNTER * 10_000_000,
        )
        processed = KeypointExtractor._normalize_and_resample_static(raw_kp, _WORKER_CFG)

        # Atomic write so Ctrl+C never leaves half-written .npy files
        tmp_path = _WORKER_CFG.CACHE_DIR / f".{stem}.tmp.npy"
        np.save(tmp_path, processed)
        os.replace(tmp_path, out_path)
        return (video_filename, True, None)
    except Exception as exc:
        return (video_filename, False, f"{type(exc).__name__}: {exc}")


class KeypointExtractor:
    """Extracts Pose and Hand landmarks using MediaPipe VIDEO mode compatible with Mobile LIVE_STREAM inference."""

    def __init__(self, config: ASLConfig = ASLConfig()):
        self.cfg = config
        self._ensure_models_exist()

    def _ensure_models_exist(self):
        """Verifies that the local .task model files exist and are non-empty."""
        for model_path in [self.cfg.POSE_MODEL_PATH, self.cfg.HAND_MODEL_PATH]:
            if not model_path.exists():
                raise FileNotFoundError(
                    f"Missing MediaPipe model file: {model_path.resolve()}. "
                    f"Please ensure it is placed in {self.cfg.MODEL_DIR.resolve()}."
                )
            if model_path.stat().st_size < 1_000_000:
                raise ValueError(
                    f"Model file {model_path.name} appears corrupted or incomplete "
                    f"({model_path.stat().st_size} bytes). Re-download it into {self.cfg.MODEL_DIR.resolve()}."
                )

    @staticmethod
    def _normalize_and_resample_static(raw_kp: np.ndarray, cfg: ASLConfig) -> np.ndarray:
        """
        Resamples variable-length frame sequence (T, 49, 3) to fixed (SEQ_LEN, 49, 3).
        Keep this exact linear resampling logic identical in your mobile app's sliding-window buffer.
        """
        seq_len = cfg.SEQ_LEN
        num_lm = cfg.NUM_LANDMARKS

        if raw_kp.shape[0] == 0:
            return np.zeros((seq_len, num_lm, 3), dtype=np.float32)

        t = raw_kp.shape[0]
        if t == seq_len:
            return raw_kp.astype(np.float32)

        indices = np.linspace(0, t - 1, seq_len)
        idx_low = np.floor(indices).astype(np.int32)
        idx_high = np.ceil(indices).astype(np.int32)
        alpha = (indices - idx_low)[:, None, None].astype(np.float32)

        resampled = (1.0 - alpha) * raw_kp[idx_low] + alpha * raw_kp[idx_high]
        return resampled.astype(np.float32)

    def extract_from_video(self, video_path: Path) -> np.ndarray:
        """Single-video extraction API (used for visualization/debugging & mobile parity verification)."""
        with _mute_cpp_info_logs():
            pose_options = vision.PoseLandmarkerOptions(
                base_options=python.BaseOptions(model_asset_path=str(self.cfg.POSE_MODEL_PATH)),
                running_mode=vision.RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            hand_options = vision.HandLandmarkerOptions(
                base_options=python.BaseOptions(model_asset_path=str(self.cfg.HAND_MODEL_PATH)),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            pose_lm = vision.PoseLandmarker.create_from_options(pose_options)
            hand_lm = vision.HandLandmarker.create_from_options(hand_options)

        try:
            raw_kp = _extract_frames_with_landmarkers(
                video_path, pose_lm, hand_lm, self.cfg, base_timestamp_ms=0
            )
            return self._normalize_and_resample_static(raw_kp, self.cfg)
        finally:
            with _mute_cpp_info_logs():
                pose_lm.close()
                hand_lm.close()

    def _collect_video_filenames(self) -> list[str]:
        """Collects video filenames from splits CSVs if present, intersected with files actually in VIDEO_DIR."""
        filenames = set()
        if self.cfg.SPLITS_DIR.exists():
            for csv_file in self.cfg.SPLITS_DIR.glob("*.csv"):
                df = pd.read_csv(csv_file)
                if self.cfg.VIDEO_COL in df.columns:
                    filenames.update(df[self.cfg.VIDEO_COL].dropna().astype(str).tolist())

        if self.cfg.VIDEO_DIR.exists():
            available = set()
            with os.scandir(self.cfg.VIDEO_DIR) as it:
                for entry in it:
                    if entry.is_file() and Path(entry.name).suffix.lower() in VIDEO_EXTENSIONS:
                        available.add(entry.name)
            if filenames:
                matched = filenames & available
                return sorted(matched if matched else available)
            return sorted(available)

        return sorted(filenames)

    def cache_dataset(self, shard_idx: int = 0, num_shards: int = 1):
        """Extracts and caches keypoints across all physical CPU cores with 3-node Proxmox sharding support."""
        if not (0 <= shard_idx < num_shards):
            raise ValueError(f"shard_idx ({shard_idx}) must satisfy 0 <= shard_idx < num_shards ({num_shards})")

        self.cfg.CACHE_DIR.mkdir(parents=True, exist_ok=True)

        # Clean up any leftover .tmp.npy files from interrupted runs
        cached_stems = set()
        with os.scandir(self.cfg.CACHE_DIR) as it:
            for entry in it:
                if not entry.is_file():
                    continue
                if entry.name.startswith(".") and entry.name.endswith(".tmp.npy"):
                    try:
                        os.remove(entry.path)
                    except OSError:
                        pass
                elif entry.name.endswith(".npy"):
                    cached_stems.add(entry.name[:-4])

        all_videos = self._collect_video_filenames()
        shard_videos = [v for i, v in enumerate(all_videos) if i % num_shards == shard_idx]
        pending_videos = [v for v in shard_videos if Path(v).stem not in cached_stems]

        print(
            f"[Env: {getattr(self.cfg, 'ENV_PROFILE', 'default')}] Shard {shard_idx + 1}/{num_shards} | "
            f"VideoDir: {self.cfg.VIDEO_DIR} | CacheDir: {self.cfg.CACHE_DIR} | "
            f"Total in shard: {len(shard_videos)} | Already cached: {len(shard_videos) - len(pending_videos)} | "
            f"Remaining: {len(pending_videos)} | Workers: {self.cfg.EXTRACT_WORKERS}"
        )

        if not pending_videos:
            print("Nothing to extract—all videos in this shard are already cached.")
            return

        failures = []
        chunksize = max(1, min(32, len(pending_videos) // (self.cfg.EXTRACT_WORKERS * 4) or 1))

        with ProcessPoolExecutor(
            max_workers=self.cfg.EXTRACT_WORKERS,
            initializer=_init_worker,
            initargs=(self.cfg,),
        ) as executor:
            results = executor.map(_worker_process_video, pending_videos, chunksize=chunksize)
            for filename, ok, err in tqdm(results, total=len(pending_videos), desc=f"Shard {shard_idx + 1}/{num_shards}"):
                if not ok:
                    failures.append((filename, err))

        print(
            f"Completed shard {shard_idx + 1}/{num_shards}. "
            f"Success: {len(pending_videos) - len(failures)}, Failed: {len(failures)}"
        )
        if failures:
            fail_log = self.cfg.CACHE_DIR / f"failed_shard_{shard_idx}.txt"
            with open(fail_log, "w", encoding="utf-8") as f:
                for fname, err in failures:
                    f.write(f"{fname}\t{err}\n")
            print(f"Failure details written to: {fail_log}")


def parse_args():
    parser = argparse.ArgumentParser(description="Multi-node CPU Keypoint Extractor for ASL SignNet")
    parser.add_argument("--data-dir", type=str, default=None, help="Override root data directory")
    parser.add_argument("--video-dir", type=str, default=None, help="Override input video directory")
    parser.add_argument("--cache-dir", type=str, default=None, help="Override output .npy cache directory")
    parser.add_argument("--splits-dir", type=str, default=None, help="Override splits CSV directory")
    parser.add_argument("--model-dir", type=str, default=None, help="Override MediaPipe .task models directory")
    parser.add_argument("--workers", type=int, default=None, help="Override worker process count (physical cores)")
    parser.add_argument("--shard-idx", type=int, default=0, help="0-based shard index for this node (0, 1, 2)")
    parser.add_argument("--num-shards", type=int, default=1, help="Total number of nodes/shards (e.g., 3)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = ASLConfig.from_overrides(
        data_dir=args.data_dir,
        video_dir=args.video_dir,
        cache_dir=args.cache_dir,
        splits_dir=args.splits_dir,
        model_dir=args.model_dir,
        workers=args.workers,
    )
    extractor = KeypointExtractor(cfg)
    extractor.cache_dataset(shard_idx=args.shard_idx, num_shards=args.num_shards)