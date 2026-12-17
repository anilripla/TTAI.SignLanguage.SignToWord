import os
from itertools import islice
from pathlib import Path

# Silence C++ MediaPipe/OpenCV logs
os.environ["GLOG_minloglevel"] = "3"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["ABSL_MIN_LOG_LEVEL"] = "3"
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"

from configuration.config import SLConfig, Landmark
from extractor.landmark_extractor import LandmarkExtractor
from feature.feature_visualizer import FeatureVisualizer


def get_nth_dataset_video(video_dir: Path, n: int = 1) -> Path:
    """Fetches the n-th .mp4 video (1-based) from the dataset directory."""
    if n < 1:
        raise ValueError("n must be >= 1")

    with os.scandir(video_dir) as entries:
        mp4_iter = (
            Path(entry.path)
            for entry in entries
            if entry.is_file() and entry.name.lower().endswith(".mp4")
        )
        selected = next(islice(mp4_iter, n - 1, n), None)

    if selected is None:
        raise IndexError(f"Could not find video #{n} in {video_dir.resolve()}")
    return selected


def main():
    cfg = SLConfig()
    extractor = LandmarkExtractor(config=cfg)
    visualizer = FeatureVisualizer(config=cfg)

    # Get the artifacts directory relative to the project root
    project_root = Path(__file__).resolve().parents[1]
    artifacts_dir = project_root / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True) 

    # Pick a single video from the dataset
    video_num = 1
    video_path = get_nth_dataset_video(cfg.VIDEO_DIR, n=video_num)
    print(f"Selected video: {video_path.name}")

    # Extract keypoints directly from this video (does not read or write cache)
    kp = extractor.extract_from_video(video_path)
    print(f"Extracted keypoints shape: {kp.shape}")

    # Render and save the contact sheet image
    output_file = artifacts_dir / f"feature_visualizer_{video_path.stem}.jpg"
    visualizer.visualize_sample_frames(
        video_path=video_path,
        output_image_path=output_file,
        num_samples=5,
        raw_kp=kp,
        landmarks_to_display=[
            Landmark.NOSE,
            Landmark.LH_INDEX_TIP,
            Landmark.LH_MIDDLE_TIP,
            Landmark.LH_THUMB_TIP,
            Landmark.LH_RING_TIP,
            Landmark.LH_PINKY_TIP
        ],
    )
    print(f"Output saved to: {output_file}")


if __name__ == "__main__":
    main()
