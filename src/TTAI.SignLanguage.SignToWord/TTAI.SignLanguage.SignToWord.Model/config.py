import os
import platform
from enum import IntEnum
from pathlib import Path


class Landmark(IntEnum):
    # Upper Body Pose (0 - 6)
    NOSE = 0
    L_SHOULDER = 1
    R_SHOULDER = 2
    L_ELBOW = 3
    R_ELBOW = 4
    L_WRIST = 5
    R_WRIST = 6

    # Left Hand Key Points (7 - 27)
    LH_WRIST = 7
    LH_THUMB_TIP = 11
    LH_INDEX_TIP = 15
    LH_MIDDLE_TIP = 19
    LH_RING_TIP = 23
    LH_PINKY_TIP = 27

    # Right Hand Key Points (28 - 48)
    RH_WRIST = 28
    RH_THUMB_TIP = 32
    RH_INDEX_TIP = 36
    RH_MIDDLE_TIP = 40
    RH_RING_TIP = 44
    RH_PINKY_TIP = 48


def _get_default_data_dir() -> Path:
    """Resolves dataset root automatically across Windows PC, Linux VM, and Cloud VM."""
    explicit_dir = os.getenv("ASL_DATA_DIR")
    if explicit_dir:
        return Path(explicit_dir)

    env_profile = os.getenv("ASL_ENV", "").strip().lower()
    if env_profile == "windows" or (not env_profile and platform.system() == "Windows"):
        return Path(r"D:\ASL_Citizen")
    if env_profile == "vm":
        return Path("/var/tmp/asl_data")
    if env_profile == "cloud":
        return Path("/opt/asl_data")

    # Default Linux VM fallback
    return Path("/var/tmp/asl_data")


def _detect_physical_cores() -> int:
    """Estimates physical core count on Windows and Linux VMs to avoid HT thrashing in MediaPipe."""
    try:
        if hasattr(os, "sched_getaffinity"):
            logical = len(os.sched_getaffinity(0))
        else:
            logical = os.cpu_count() or 2
    except Exception:
        logical = os.cpu_count() or 2

    if platform.system() == "Linux" and os.path.exists("/proc/cpuinfo"):
        try:
            core_ids = set()
            cur_phys = "0"
            with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("physical id"):
                        cur_phys = line.split(":", 1)[1].strip()
                    elif line.startswith("core id"):
                        core_ids.add((cur_phys, line.split(":", 1)[1].strip()))
            if core_ids:
                return max(1, len(core_ids))
        except Exception:
            pass

    return max(1, logical // 2) if logical >= 4 else max(1, logical)


class ASLConfig:
    ENV_PROFILE = os.getenv("ASL_ENV", "windows" if platform.system() == "Windows" else "vm").lower()
    DATA_DIR = _get_default_data_dir()

    VIDEO_DIR = Path(os.getenv("ASL_VIDEO_DIR", str(DATA_DIR / "videos")))
    CACHE_DIR = Path(os.getenv("ASL_CACHE_DIR", str(DATA_DIR / "processed_cache")))
    SPLITS_DIR = Path(os.getenv("ASL_SPLITS_DIR", str(DATA_DIR / "splits")))

    # MediaPipe Tasks Model Paths (keep consistent between training & mobile app)
    MODEL_DIR = Path(os.getenv("ASL_MODEL_DIR", "./models"))
    POSE_MODEL_PATH = MODEL_DIR / os.getenv("ASL_POSE_MODEL", "pose_landmarker_lite.task")
    HAND_MODEL_PATH = MODEL_DIR / os.getenv("ASL_HAND_MODEL", "hand_landmarker.task")

    # CSV Column Names
    VIDEO_COL = "Video file"
    LABEL_COL = "Gloss"

    # PoseLandmarker Indices (out of 33 Pose points)
    POSE_UPPER = [0, 11, 12, 13, 14, 15, 16]

    NOSE_IDX = Landmark.NOSE
    L_SHOULDER_IDX = Landmark.L_SHOULDER
    R_SHOULDER_IDX = Landmark.R_SHOULDER
    LH_START = Landmark.LH_WRIST
    RH_START = Landmark.RH_WRIST

    SEQ_LEN = 64
    NUM_LANDMARKS = 49
    # 49*9 (Global Pos, Vel, Acc = 441) + 42*3 (Wrist-Centered LH & RH = 126) = 567
    IN_FEATURES = (NUM_LANDMARKS * 3 * 3) + (42 * 3)

    # Mobile-aligned preprocessing settings
    MAX_FRAME_WIDTH = 640
    STRIDE_MULTIPLIER = 1.25
    POSE_VISIBILITY_THRESH = 0.35

    BATCH_SIZE = 64
    EPOCHS = 60
    LR = 1e-3
    WEIGHT_DECAY = 1e-2
    HIDDEN_DIM = 384

    CPU_CORES = _detect_physical_cores()
    NUM_WORKERS = max(0, min(4, CPU_CORES - 1))
    EXTRACT_WORKERS = int(os.getenv("ASL_EXTRACT_WORKERS", str(CPU_CORES)))
    SEED = 42

    @classmethod
    def from_overrides(
        cls,
        data_dir: str | Path | None = None,
        video_dir: str | Path | None = None,
        cache_dir: str | Path | None = None,
        splits_dir: str | Path | None = None,
        model_dir: str | Path | None = None,
        workers: int | None = None,
    ) -> "ASLConfig":
        """Creates a configured instance with optional CLI/runtime path overrides."""
        cfg = cls()
        if data_dir:
            cfg.DATA_DIR = Path(data_dir)
            cfg.VIDEO_DIR = cfg.DATA_DIR / "videos"
            cfg.CACHE_DIR = cfg.DATA_DIR / "processed_cache"
            cfg.SPLITS_DIR = cfg.DATA_DIR / "splits"
        if video_dir:
            cfg.VIDEO_DIR = Path(video_dir)
        if cache_dir:
            cfg.CACHE_DIR = Path(cache_dir)
        if splits_dir:
            cfg.SPLITS_DIR = Path(splits_dir)
        if model_dir:
            cfg.MODEL_DIR = Path(model_dir)
            cfg.POSE_MODEL_PATH = cfg.MODEL_DIR / os.getenv("ASL_POSE_MODEL", "pose_landmarker_lite.task")
            cfg.HAND_MODEL_PATH = cfg.MODEL_DIR / os.getenv("ASL_HAND_MODEL", "hand_landmarker.task")
        if workers is not None and workers > 0:
            cfg.EXTRACT_WORKERS = workers
        return cfg