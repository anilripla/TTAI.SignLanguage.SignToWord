import contextlib
import io
from pathlib import Path
import tempfile
from unittest.mock import MagicMock, patch
import numpy as np

import configuration.config as config_mod
from configuration.config import SLConfig
import extractor.landmark_extractor as extractor_mod
from extractor.landmark_extractor import LandmarkExtractor


def _create_dummy_models(base_dir: Path) -> Path:
    """Creates non-empty dummy .task files so LandmarkExtractor passes model checks."""
    model_dir = base_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    for filename in ("pose_landmarker_full.task", "hand_landmarker.task"):
        p = model_dir / filename
        p.write_bytes(b"x" * 1_500_000)
    return model_dir


@contextlib.contextmanager
def _temp_env(overrides: dict[str, str | None]):
    """Temporarily sets or unsets environment variables for a test case."""
    previous = {k: extractor_mod.os.environ.get(k) for k in overrides}
    try:
        for k, v in overrides.items():
            if v is None:
                extractor_mod.os.environ.pop(k, None)
            else:
                extractor_mod.os.environ[k] = v
        yield
    finally:
        for k, v in previous.items():
            if v is None:
                extractor_mod.os.environ.pop(k, None)
            else:
                extractor_mod.os.environ[k] = v


def test_asl_config_overrides_and_worker_validation(tmp_path: Path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    env_overrides = {
        "ASL_VIDEO_DIR": str(tmp_path / "env_videos"),
        "ASL_CACHE_DIR": str(tmp_path / "env_cache"),
        "ASL_SPLITS_DIR": str(tmp_path / "env_splits"),
        "ASL_EXTRACT_WORKERS": "6",
    }
    with _temp_env(env_overrides):
        data_root = tmp_path / "custom_data"
        cfg = SLConfig.from_overrides(data_dir=data_root, workers=3)

        assert cfg.DATA_DIR == data_root
        assert cfg.VIDEO_DIR == tmp_path / "env_videos"
        assert cfg.CACHE_DIR == tmp_path / "env_cache"
        assert cfg.SPLITS_DIR == tmp_path / "env_splits"
        assert cfg.EXTRACT_WORKERS == 3
        assert cfg.NUM_WORKERS == 2

        cfg_env_workers = SLConfig.from_overrides(data_dir=data_root)
        assert cfg_env_workers.EXTRACT_WORKERS == 6

        for bad_workers in (0, -2):
            raised = False
            try:
                SLConfig.from_overrides(workers=bad_workers)
            except ValueError as exc:
                raised = "workers must be >= 1" in str(exc)
            assert raised, f"Expected ValueError for workers={bad_workers}"


def test_dynamic_env_profile():
    with _temp_env({"ASL_ENV": "cloud"}):
        assert config_mod._resolve_env_profile() == "cloud"
        cfg_cloud = SLConfig.from_overrides()
        assert cfg_cloud.ENV_PROFILE == "cloud"

    with _temp_env({"ASL_ENV": "vm"}):
        cfg_vm = SLConfig.from_overrides()
        assert cfg_vm.ENV_PROFILE == "vm"


def test_resample_avoids_zero_dropout_interpolation():
    cfg = SLConfig()
    cfg.SEQ_LEN = 5
    cfg.NUM_LANDMARKS = 2

    raw = np.zeros((2, 2, 3), dtype=np.float32)
    raw[0, 0] = [1.0, 1.0, 1.0]
    raw[1, 0] = [0.0, 0.0, 0.0]

    resampled = LandmarkExtractor._normalize_and_resample_static(raw, cfg)
    assert resampled.shape == (5, 2, 3)
    assert resampled.dtype == np.float32

    assert np.array_equal(resampled[0, 0], np.array([1.0, 1.0, 1.0], dtype=np.float32))
    assert np.array_equal(resampled[1, 0], np.array([1.0, 1.0, 1.0], dtype=np.float32))
    assert np.array_equal(resampled[2, 0], np.array([0.0, 0.0, 0.0], dtype=np.float32))
    assert np.array_equal(resampled[4, 0], np.array([0.0, 0.0, 0.0], dtype=np.float32))


def test_shard_scoped_cache_validation_and_stale_fail_log_cleanup(tmp_path: Path, dummy_models: Path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    video_dir = tmp_path / "videos"
    cache_dir = tmp_path / "cache"
    splits_dir = tmp_path / "empty_splits"
    video_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    for name in ("v0.mp4", "v1.mp4", "v2.mp4", "v3.mp4"):
        (video_dir / name).write_bytes(b"fake-video")

    expected_shape = (16, 49, 3)

    np.save(cache_dir / "v0.npy", np.ones(expected_shape, dtype=np.float32))
    (cache_dir / "v2.npy").write_bytes(b"corrupt-bytes")
    (cache_dir / "v1.npy").write_bytes(b"other-shard-corrupt")

    stale_log = cache_dir / "failed_shard_0.txt"
    stale_log.write_text("v2.mp4\tSomePreviousError\n", encoding="utf-8")

    cfg = SLConfig.from_overrides(
        video_dir=video_dir,
        cache_dir=cache_dir,
        splits_dir=splits_dir,
        model_dir=dummy_models,
        workers=1,
    )
    cfg.SEQ_LEN = 16
    cfg.NUM_LANDMARKS = 49

    extracted_calls = []

    def fake_worker(video_filename: str):
        extracted_calls.append(video_filename)
        stem = Path(video_filename).stem
        out = cache_dir / f"{stem}.npy"
        np.save(out, np.full(expected_shape, 2.0, dtype=np.float32))
        return (video_filename, True, None)

    class DummyExecutor:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def map(self, fn, iterable, chunksize=1):
            return [fake_worker(item) for item in iterable]

    with (
        patch.object(extractor_mod, "ProcessPoolExecutor", DummyExecutor),
        patch.object(extractor_mod, "_init_worker", lambda *args, **kwargs: None),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        ext = LandmarkExtractor(config=cfg)
        ext.cache_dataset(shard_idx=0, num_shards=2)

    assert extracted_calls == ["v2.mp4"]
    assert not stale_log.exists()
    assert (cache_dir / "v1.npy").read_bytes() == b"other-shard-corrupt"

    repaired = np.load(cache_dir / "v2.npy")
    assert repaired.shape == expected_shape
    assert np.allclose(repaired, 2.0)


def test_negative_frame_count_clamps_stride_to_one(tmp_path: Path, dummy_models: Path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    video_path = tmp_path / "broken_meta.mp4"
    video_path.write_bytes(b"dummy")

    cfg = SLConfig.from_overrides(model_dir=dummy_models)
    cfg.SEQ_LEN = 8
    cfg.NUM_LANDMARKS = 49

    frames = [np.zeros((120, 160, 3), dtype=np.uint8), np.zeros((120, 160, 3), dtype=np.uint8)]
    read_iter = iter([(True, frames[0]), (True, frames[1]), (False, None)])

    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True

    def fake_get(prop):
        if prop == extractor_mod.cv2.CAP_PROP_FRAME_COUNT:
            return -5.0
        if prop == extractor_mod.cv2.CAP_PROP_FPS:
            return 30.0
        return 0.0

    mock_cap.get.side_effect = fake_get
    mock_cap.read.side_effect = lambda: next(read_iter)
    mock_cap.grab.return_value = True

    mock_pose_res = MagicMock()
    mock_pose_res.pose_landmarks = []
    mock_hand_res = MagicMock()
    mock_hand_res.hand_landmarks = []
    mock_hand_res.handedness = []

    mock_pose = MagicMock()
    mock_pose.detect_for_video.return_value = mock_pose_res
    mock_hand = MagicMock()
    mock_hand.detect_for_video.return_value = mock_hand_res

    with (
        patch.object(extractor_mod.cv2, "VideoCapture", lambda _: mock_cap),
        patch.object(extractor_mod.mp, "Image", lambda **kwargs: kwargs["data"]),
    ):
        out = extractor_mod._extract_frames_with_landmarkers(
            video_path=video_path,
            pose_landmarker=mock_pose,
            hand_landmarker=mock_hand,
            cfg=cfg,
            base_timestamp_ms=0,
        )

    assert out.shape == (2, 49, 3)
    assert mock_pose.detect_for_video.call_count == 2


def run_all_tests() -> int:
    passed = 0
    failed = 0

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_path = Path(tmp_str)
        models_dir = _create_dummy_models(tmp_path)

        test_cases = [
            ("test_asl_config_overrides_and_worker_validation", lambda: test_asl_config_overrides_and_worker_validation(tmp_path / "case1")),
            ("test_dynamic_env_profile", test_dynamic_env_profile),
            ("test_resample_avoids_zero_dropout_interpolation", test_resample_avoids_zero_dropout_interpolation),
            ("test_shard_scoped_cache_validation_and_stale_fail_log_cleanup", lambda: test_shard_scoped_cache_validation_and_stale_fail_log_cleanup(tmp_path / "case4", models_dir)),
            ("test_negative_frame_count_clamps_stride_to_one", lambda: test_negative_frame_count_clamps_stride_to_one(tmp_path / "case5", models_dir)),
        ]

        for name, fn in test_cases:
            try:
                fn()
                print(f"[PASS] {name}")
                passed += 1
            except AssertionError as exc:
                print(f"[FAIL] {name}: {exc}")
                failed += 1
            except Exception as exc:
                print(f"[ERROR] {name}: {type(exc).__name__}: {exc}")
                failed += 1

    print(f"\nSummary: {passed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(run_all_tests())