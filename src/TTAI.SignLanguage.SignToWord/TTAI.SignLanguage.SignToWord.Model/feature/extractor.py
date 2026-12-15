import atexit
from concurrent.futures import ProcessPoolExecutor
import contextlib
import logging
import os
from pathlib import Path
import threading
import warnings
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

from configuration.config import ASLConfig

# Module-level worker state (initialized once per CPU worker process)
_WORKER_POSE = None
_WORKER_HAND = None
_WORKER_CFG = None
_WORKER_SHARD_IDX = 0
_VIDEO_COUNTER = 0
_STDERR_LOCK = threading.Lock()

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


@contextlib.contextmanager
def _mute_cpp_info_logs():
    """Thread-safe suppression of C++ stderr chatter during landmarker creation."""
    with _STDERR_LOCK:
        devnull = os.open(os.devnull, os.O_WRONLY)
        old_stderr = os.dup(2)
        try:
            os.dup2(devnull, 2)
            yield
        finally:
            try:
                os.dup2(old_stderr, 2)
            finally:
                os.close(devnull)
                os.close(old_stderr)


def _create_landmarkers(cfg: ASLConfig) -> tuple[vision.PoseLandmarker, vision.HandLandmarker]:
    """Creates Pose and Hand VIDEO landmarkers with C++ startup logs suppressed."""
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
        pose_lm = vision.PoseLandmarker.create_from_options(pose_options)
        hand_lm = vision.HandLandmarker.create_from_options(hand_options)
    return pose_lm, hand_lm


def _init_worker(cfg: ASLConfig, shard_idx: int):
    """Initializes MediaPipe VIDEO landmarkers once per worker process and registers cleanup."""
    global _WORKER_POSE, _WORKER_HAND, _WORKER_CFG, _WORKER_SHARD_IDX, _VIDEO_COUNTER
    cv2.setNumThreads(0)
    _WORKER_CFG = cfg
    _WORKER_SHARD_IDX = shard_idx
    _VIDEO_COUNTER = 0

    pose_lm, hand_lm = _create_landmarkers(cfg)
    _WORKER_POSE = pose_lm
    _WORKER_HAND = hand_lm

    def _cleanup(p_lm=pose_lm, h_lm=hand_lm):
        try:
            if p_lm is not None:
                p_lm.close()
            if h_lm is not None:
                h_lm.close()
        except Exception:
            pass

    atexit.register(_cleanup)


def _is_valid_cached_array(npy_path: Path, expected_shape: tuple[int, int, int]) -> bool:
    """Returns True if npy_path is a readable, non-empty keypoint array with expected_shape."""
    try:
        if not npy_path.exists() or npy_path.stat().st_size == 0:
            return False
        arr = np.load(npy_path, allow_pickle=False)
        if not isinstance(arr, np.ndarray) or arr.shape != expected_shape:
            return False
        if not np.isfinite(arr).all():
            return False
        return bool(np.any(arr != 0.0))
    except Exception:
        return False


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

    raw_frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    total_frames = int(raw_frame_count) if raw_frame_count and not np.isnan(raw_frame_count) else 0
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0.0 or np.isnan(fps):
        fps = 30.0
    frame_step_ms = max(1, int(round(1000.0 / fps)))

    max_samples = max(1, int(cfg.SEQ_LEN * getattr(cfg, "STRIDE_MULTIPLIER", 1.25)))
    stride = max(1, total_frames // max_samples) if total_frames > 0 else 1

    frames_kp = []
    pose_upper = cfg.POSE_UPPER
    vis_thresh = getattr(cfg, "POSE_VISIBILITY_THRESH", 0.35)
    max_w = max(1, int(getattr(cfg, "MAX_FRAME_WIDTH", 640)))
    frame_idx = 0
    last_timestamp_ms = base_timestamp_ms - 1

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

            # Aspect-preserving downscale matches mobile camera resolution & normalized [0, 1] space
            h, w = frame.shape[:2]
            if w > max_w:
                scale = max_w / float(w)
                target_h = max(1, int(h * scale))
                frame = cv2.resize(frame, (max_w, target_h), interpolation=cv2.INTER_AREA)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            candidate_ts = base_timestamp_ms + (frame_idx * frame_step_ms)
            timestamp_ms = max(last_timestamp_ms + 1, candidate_ts)
            last_timestamp_ms = timestamp_ms

            pose_res = pose_landmarker.detect_for_video(mp_image, timestamp_ms)
            hand_res = hand_landmarker.detect_for_video(mp_image, timestamp_ms)

            # Extract the 7 Upper Body Pose points (anatomical Left/Right)
            pose = np.zeros((7, 3), dtype=np.float32)
            if pose_res.pose_landmarks:
                lms = pose_res.pose_landmarks[0]
                for out_idx, lm_idx in enumerate(pose_upper):
                    lm = lms[lm_idx]
                    if (0.0 <= lm.x <= 1.0) and (0.0 <= lm.y <= 1.0) and getattr(lm, "visibility", 1.0) >= vis_thresh:
                        pose[out_idx] = (lm.x, lm.y, lm.z)

            # MediaPipe Tasks HandLandmarker returns anatomical handedness directly on unmirrored images:
            # "Left" -> signer's anatomical Left hand (indices 7..27)
            # "Right" -> signer's anatomical Right hand (indices 28..48)
            lh = np.zeros((21, 3), dtype=np.float32)
            rh = np.zeros((21, 3), dtype=np.float32)
            lh_set = False
            rh_set = False

            if hand_res.hand_landmarks and hand_res.handedness:
                for hand_lms, handedness_list in zip(hand_res.hand_landmarks, hand_res.handedness):
                    label = handedness_list[0].category_name if handedness_list else ""
                    if label == "Left" and not lh_set:
                        target = lh
                        lh_set = True
                    elif label == "Right" and not rh_set:
                        target = rh
                        rh_set = True
                    elif not lh_set:
                        target = lh
                        lh_set = True
                    elif not rh_set:
                        target = rh
                        rh_set = True
                    else:
                        continue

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

    tmp_path = _WORKER_CFG.CACHE_DIR / f".{stem}.s{_WORKER_SHARD_IDX}.tmp.npy"
    try:
        _VIDEO_COUNTER += 1
        # 60,000 ms gap per video avoids 32-bit signed int timestamp overflow (>35k videos/worker)
        raw_kp = _extract_frames_with_landmarkers(
            vid_path,
            _WORKER_POSE,
            _WORKER_HAND,
            _WORKER_CFG,
            base_timestamp_ms=_VIDEO_COUNTER * 60_000,
        )
        processed = KeypointExtractor._normalize_and_resample_static(raw_kp, _WORKER_CFG)

        # Shard-scoped atomic write so parallel shards never collide or delete each other's temp files
        with open(tmp_path, "wb") as f:
            np.save(f, processed)
        os.replace(tmp_path, out_path)
        return (video_filename, True, None)
    except Exception as exc:
        try:
            if tmp_path.exists():
                os.remove(tmp_path)
        except OSError:
            pass
        return (video_filename, False, f"{type(exc).__name__}: {exc}")


class KeypointExtractor:
    """Extracts Pose and Hand landmarks using MediaPipe VIDEO mode compatible with Mobile LIVE_STREAM inference."""

    def __init__(self, config: ASLConfig | None = None):
        self.cfg = config or ASLConfig()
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
        Avoids interpolating valid landmarks with (0, 0, 0) dropout frames to prevent velocity spikes.
        Keep this exact resampling logic identical in your mobile app's sliding-window buffer.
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

        low_pts = raw_kp[idx_low]
        high_pts = raw_kp[idx_high]
        low_valid = np.any(low_pts != 0.0, axis=-1, keepdims=True)
        high_valid = np.any(high_pts != 0.0, axis=-1, keepdims=True)
        both_valid = low_valid & high_valid

        interp = (1.0 - alpha) * low_pts + alpha * high_pts
        nearest = np.where(alpha < 0.5, low_pts, high_pts)
        resampled = np.where(both_valid, interp, nearest)
        return resampled.astype(np.float32)

    def extract_from_video(self, video_path: Path) -> np.ndarray:
        """Single-video extraction API (used for visualization/debugging & mobile parity verification)."""
        path = Path(video_path)
        if not path.exists():
            raise FileNotFoundError(f"Video file not found: {path.resolve()}")

        pose_lm, hand_lm = _create_landmarkers(self.cfg)
        try:
            raw_kp = _extract_frames_with_landmarkers(
                path, pose_lm, hand_lm, self.cfg, base_timestamp_ms=0
            )
            return KeypointExtractor._normalize_and_resample_static(raw_kp, self.cfg)
        finally:
            pose_lm.close()
            hand_lm.close()

    def _collect_video_filenames(self) -> list[str]:
        """Collects video filenames from splits CSVs if present, intersected with files actually in VIDEO_DIR."""
        if not self.cfg.VIDEO_DIR.exists():
            raise FileNotFoundError(
                f"Video directory not found: {self.cfg.VIDEO_DIR.resolve()}. "
                f"Pass --video-dir or set ASL_VIDEO_DIR."
            )

        has_split_col = False
        filenames = set()
        if self.cfg.SPLITS_DIR.exists():
            for csv_file in self.cfg.SPLITS_DIR.glob("*.csv"):
                df = pd.read_csv(csv_file)
                if self.cfg.VIDEO_COL in df.columns:
                    has_split_col = True
                    for raw_name in df[self.cfg.VIDEO_COL].dropna().astype(str):
                        cleaned = raw_name.strip()
                        if cleaned:
                            filenames.add(Path(cleaned).name)

        available = set()
        with os.scandir(self.cfg.VIDEO_DIR) as it:
            for entry in it:
                if entry.is_file() and Path(entry.name).suffix.lower() in VIDEO_EXTENSIONS:
                    available.add(entry.name)

        if has_split_col:
            matched = filenames & available
            if not matched and filenames:
                logging.warning(
                    "Split CSVs in %s listed %d video names under '%s', but 0 matched files in %s.",
                    self.cfg.SPLITS_DIR,
                    len(filenames),
                    self.cfg.VIDEO_COL,
                    self.cfg.VIDEO_DIR,
                )
            return sorted(matched)
        return sorted(available)

    def cache_dataset(self, shard_idx: int = 0, num_shards: int = 1):
        """Extracts and caches keypoints across all physical CPU cores with multi-node sharding support."""
        if not (0 <= shard_idx < num_shards):
            raise ValueError(f"shard_idx ({shard_idx}) must satisfy 0 <= shard_idx < num_shards ({num_shards})")

        self.cfg.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        fail_log = self.cfg.CACHE_DIR / f"failed_shard_{shard_idx}.txt"

        # Clean up leftover .tmp.npy files belonging only to this shard
        shard_suffix = f".s{shard_idx}.tmp.npy"
        with os.scandir(self.cfg.CACHE_DIR) as it:
            for entry in it:
                if not entry.is_file() or not entry.name.startswith("."):
                    continue
                is_own_shard_tmp = entry.name.endswith(shard_suffix)
                is_legacy_unsharded_tmp = (
                    num_shards == 1
                    and entry.name.endswith(".tmp.npy")
                    and ".s" not in entry.name
                )
                if is_own_shard_tmp or is_legacy_unsharded_tmp:
                    try:
                        os.remove(entry.path)
                    except OSError:
                        pass

        all_videos = self._collect_video_filenames()
        shard_videos = [v for i, v in enumerate(all_videos) if i % num_shards == shard_idx]
        shard_stems = {Path(v).stem for v in shard_videos}

        expected_shape = (self.cfg.SEQ_LEN, self.cfg.NUM_LANDMARKS, 3)
        cached_stems = set()
        invalid_cache_count = 0
        for stem in shard_stems:
            npy_path = self.cfg.CACHE_DIR / f"{stem}.npy"
            if npy_path.exists():
                if _is_valid_cached_array(npy_path, expected_shape):
                    cached_stems.add(stem)
                else:
                    invalid_cache_count += 1

        if invalid_cache_count > 0:
            logging.warning(
                "Found %d corrupted or empty .npy cache file(s) for shard %d in %s; they will be re-extracted.",
                invalid_cache_count,
                shard_idx + 1,
                self.cfg.CACHE_DIR,
            )

        pending_videos = [v for v in shard_videos if Path(v).stem not in cached_stems]

        print(
            f"[Env: {getattr(self.cfg, 'ENV_PROFILE', 'default')}] Shard {shard_idx + 1}/{num_shards} | "
            f"VideoDir: {self.cfg.VIDEO_DIR} | CacheDir: {self.cfg.CACHE_DIR} | "
            f"Total in shard: {len(shard_videos)} | Already cached: {len(shard_videos) - len(pending_videos)} | "
            f"Remaining: {len(pending_videos)} | Workers: {self.cfg.EXTRACT_WORKERS}"
        )

        if not pending_videos:
            if fail_log.exists():
                try:
                    os.remove(fail_log)
                except OSError:
                    pass
            print("Nothing to extract—all videos in this shard are already cached.")
            return

        failures = []
        chunksize = max(1, min(32, len(pending_videos) // (self.cfg.EXTRACT_WORKERS * 4) or 1))

        with ProcessPoolExecutor(
            max_workers=self.cfg.EXTRACT_WORKERS,
            initializer=_init_worker,
            initargs=(self.cfg, shard_idx),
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
            with open(fail_log, "w", encoding="utf-8") as f:
                for fname, err in failures:
                    f.write(f"{fname}\t{err}\n")
            print(f"Failure details written to: {fail_log}")
        elif fail_log.exists():
            try:
                os.remove(fail_log)
            except OSError:
                pass