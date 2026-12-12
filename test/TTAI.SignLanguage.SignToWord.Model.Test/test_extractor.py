from itertools import islice
import os
from pathlib import Path

from config import ASLConfig, Landmark
from extractor import KeypointExtractor
from visualizer import SampleVisualizer

def get_nth_video(video_dir: Path, n: int) -> Path:
    """Fetches the n-th .mp4 file (1-based) lazily without scanning or sorting the entire directory."""
    if n < 1:
        raise ValueError("video_num must be >= 1")

    with os.scandir(video_dir) as entries:
        mp4_iter = (
            Path(entry.path)
            for entry in entries
            if entry.is_file() and entry.name.lower().endswith(".mp4")
        )
        # Skip the first (n - 1) items and grab only the n-th item, then stop immediately
        selected = next(islice(mp4_iter, n - 1, n), None)

    if selected is None:
        raise IndexError(f"Could not find video #{n} in {video_dir.resolve()}")
    return selected

def main():
    cfg = ASLConfig()
    extractor = KeypointExtractor(config=cfg)
    visualizer = SampleVisualizer(config=cfg)

    #  Pick by 1-based placement lazily (only reads up to video_num entries)
    video_num = 1
    test_vid = get_nth_video(cfg.VIDEO_DIR, video_num)
    print(f"Selected video #{video_num}: {test_vid.name}")

    # Extract raw (T, 49, 3) landmarks
    raw_kp = extractor.extract_from_video(test_vid)
    print(f"Raw keypoints shape: {raw_kp.shape}")

    # Normalize and resample to (64, 49, 3)
    processed_kp = extractor.normalize_and_resample(raw_kp)
    print(f"Processed keypoints shape: {processed_kp.shape}")

    # Save visual contact sheet displaying ONLY the requested landmarks
    out_img = Path(f"landmark_check_{video_num}.jpg")
    visualizer.visualize_sample_frames(
        video_path=test_vid,
        output_image_path=out_img,
        num_samples=5,
        raw_kp=raw_kp,
        landmarks_to_display=[Landmark.NOSE],
    )

if __name__ == "__main__":
    main()
