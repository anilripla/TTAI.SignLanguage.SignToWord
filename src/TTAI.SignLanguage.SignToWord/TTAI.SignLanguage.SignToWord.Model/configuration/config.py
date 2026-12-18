import os
import platform
from enum import IntEnum
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]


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


def _resolve_env_profile() -> str:
    """Resolves the active environment profile dynamically from ASL_ENV or OS."""
    explicit_env = os.getenv("ASL_ENV", "").strip().lower()
    if explicit_env:
        return explicit_env
    return "windows" if platform.system() == "Windows" else "vm"


def _get_default_data_dir() -> Path:
    """Resolves dataset root automatically across Windows PC, Linux VM, and Cloud VM."""
    explicit_dir = os.getenv("ASL_DATA_DIR", "").strip()
    if explicit_dir:
        return Path(explicit_dir)

    env_profile = _resolve_env_profile()
    if env_profile == "windows" or (not os.getenv("ASL_ENV", "").strip() and platform.system() == "Windows"):
        return Path(r"D:\ASL_Citizen")
    if env_profile == "vm":
        return Path("/var/tmp/asl_data")
    if env_profile == "cloud":
        return Path("/opt/asl_data")

    return Path("/var/tmp/asl_data")


def _get_cgroup_cpu_limit() -> int | None:
    """Returns container CPU quota on Linux (cgroups v2 and v1), or None if unlimited."""
    if platform.system() != "Linux":
        return None
    try:
        # cgroups v2
        cpu_max = Path("/sys/fs/cgroup/cpu.max")
        if cpu_max.exists():
            parts = cpu_max.read_text(encoding="utf-8").strip().split()
            if len(parts) == 2 and parts[0] != "max":
                quota_cores = int(parts[0]) / int(parts[1])
                return max(1, round(quota_cores))

        # cgroups v1
        quota_file = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
        period_file = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
        if quota_file.exists() and period_file.exists():
            quota = int(quota_file.read_text(encoding="utf-8").strip())
            period = int(period_file.read_text(encoding="utf-8").strip())
            if quota > 0 and period > 0:
                return max(1, round(quota / period))
    except Exception:
        pass
    return None


def _detect_physical_cores() -> int:
    """Estimates physical core count on Windows and Linux VMs without exceeding cgroup quotas."""
    try:
        if hasattr(os, "sched_getaffinity"):
            logical = len(os.sched_getaffinity(0))
        else:
            logical = os.cpu_count() or 2
    except Exception:
        logical = os.cpu_count() or 2

    cores = max(1, logical // 2) if logical >= 4 else max(1, logical)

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
                cores = max(1, min(len(core_ids), logical))
        except Exception:
            pass

    cgroup_limit = _get_cgroup_cpu_limit()
    if cgroup_limit is not None:
        cores = min(cores, cgroup_limit)

    return max(1, cores)


def _parse_extract_workers(default_cores: int) -> int:
    raw = os.getenv("ASL_EXTRACT_WORKERS", "").strip()
    if not raw:
        return max(1, default_cores)
    try:
        parsed = int(raw)
        return max(1, parsed)
    except ValueError:
        return max(1, default_cores)


class SLConfig:
    ENV_PROFILE = _resolve_env_profile()
    DATA_DIR = _get_default_data_dir()
    VIDEO_DIR = Path(os.getenv("ASL_VIDEO_DIR") or DATA_DIR / "videos")
    CACHE_DIR = Path(os.getenv("ASL_CACHE_DIR") or DATA_DIR / "processed_cache")
    SPLITS_DIR = Path(os.getenv("ASL_SPLITS_DIR") or DATA_DIR / "splits")
    CHECKPOINT_DIR = Path(os.getenv("ASL_CHECKPOINT_DIR") or DATA_DIR / "checkpoints")

    # MediaPipe Tasks Model Paths (keep consistent between training & mobile app)
    MODEL_DIR = Path(os.getenv("ASL_MODEL_DIR") or BASE_DIR / "models")
    POSE_MODEL_PATH = MODEL_DIR / (os.getenv("ASL_POSE_MODEL") or "pose_landmarker_full.task")
    HAND_MODEL_PATH = MODEL_DIR / (os.getenv("ASL_HAND_MODEL") or "hand_landmarker.task")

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
    IN_FEATURES = (NUM_LANDMARKS * 3 * 3) + (42 * 3) + (40 * 3)

    # Mobile-aligned preprocessing settings
    MAX_FRAME_WIDTH = 640
    STRIDE_MULTIPLIER = 1.25
    POSE_VISIBILITY_THRESH = 0.35

    BATCH_SIZE = 64
    EPOCHS = 60
    LR = 1e-3
    WEIGHT_DECAY = 1e-2
    HIDDEN_DIM = 512

    CPU_CORES = _detect_physical_cores()
    NUM_WORKERS = max(0, min(4, CPU_CORES - 1))
    EXTRACT_WORKERS = _parse_extract_workers(CPU_CORES)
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
    ) -> "SLConfig":
        """Creates a configured instance with optional CLI/runtime path overrides."""
        if workers is not None and workers < 1:
            raise ValueError(f"workers must be >= 1, got {workers}")

        cfg = cls()
        cfg.ENV_PROFILE = _resolve_env_profile()

        env_video = os.getenv("ASL_VIDEO_DIR", "").strip()
        env_cache = os.getenv("ASL_CACHE_DIR", "").strip()
        env_splits = os.getenv("ASL_SPLITS_DIR", "").strip()
        env_model = os.getenv("ASL_MODEL_DIR", "").strip()

        if data_dir:
            cfg.DATA_DIR = Path(data_dir)
            if not video_dir:
                cfg.VIDEO_DIR = Path(env_video) if env_video else cfg.DATA_DIR / "videos"
            if not cache_dir:
                cfg.CACHE_DIR = Path(env_cache) if env_cache else cfg.DATA_DIR / "processed_cache"
            if not splits_dir:
                cfg.SPLITS_DIR = Path(env_splits) if env_splits else cfg.DATA_DIR / "splits"

        if video_dir:
            cfg.VIDEO_DIR = Path(video_dir)
        if cache_dir:
            cfg.CACHE_DIR = Path(cache_dir)
        if splits_dir:
            cfg.SPLITS_DIR = Path(splits_dir)

        if model_dir:
            cfg.MODEL_DIR = Path(model_dir)
        elif env_model:
            cfg.MODEL_DIR = Path(env_model)

        if model_dir or env_model:
            cfg.POSE_MODEL_PATH = cfg.MODEL_DIR / (os.getenv("ASL_POSE_MODEL") or "pose_landmarker_full.task")
            cfg.HAND_MODEL_PATH = cfg.MODEL_DIR / (os.getenv("ASL_HAND_MODEL") or "hand_landmarker.task")

        if workers is not None:
            cfg.EXTRACT_WORKERS = workers
            cfg.NUM_WORKERS = max(0, min(4, workers - 1))
        else:
            cfg.EXTRACT_WORKERS = _parse_extract_workers(cfg.CPU_CORES)

        return cfg