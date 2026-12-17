import os

# Silence C++ TensorFlow Lite, Abseil, and OpenCV/FFmpeg INFO/WARNING logs before any imports
os.environ["GLOG_minloglevel"] = "3"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["ABSL_MIN_LOG_LEVEL"] = "3"
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"
os.environ["OPENCV_FFMPEG_LOGLEVEL"] = "16"

# Prevent BLAS/OpenMP thread oversubscription across worker processes
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
from configuration.config import SLConfig
from extractor.landmark_extractor import LandmarkExtractor


def parse_args():
    parser = argparse.ArgumentParser(description="Extract and cache ASL video keypoints.")
    parser.add_argument("--data-dir", type=str, default=None, help="Override root data directory")
    parser.add_argument("--video-dir", type=str, default=None, help="Override input video directory")
    parser.add_argument("--cache-dir", type=str, default=None, help="Override output .npy cache directory")
    parser.add_argument("--splits-dir", type=str, default=None, help="Override splits CSV directory")
    parser.add_argument("--model-dir", type=str, default=None, help="Override MediaPipe .task models directory")
    parser.add_argument("--workers", type=int, default=None, help="Number of CPU worker processes (default: cfg.EXTRACT_WORKERS)")
    parser.add_argument("--shard", "--shard-idx", dest="shard_idx", type=int, default=0, help="0-based index of this node/PC (default: 0)")
    parser.add_argument("--num-shards", type=int, default=1, help="Total number of nodes/PCs splitting the dataset (default: 1)")

    args = parser.parse_args()

    if args.num_shards < 1:
        parser.error("--num-shards must be >= 1")
    if not (0 <= args.shard_idx < args.num_shards):
        parser.error(f"--shard/--shard-idx ({args.shard_idx}) must satisfy 0 <= shard_idx < num_shards ({args.num_shards})")
    if args.workers is not None and args.workers < 1:
        parser.error("--workers must be >= 1")

    return args


if __name__ == "__main__":
    args = parse_args()

    cfg = SLConfig.from_overrides(
        data_dir=args.data_dir,
        video_dir=args.video_dir,
        cache_dir=args.cache_dir,
        splits_dir=args.splits_dir,
        model_dir=args.model_dir,
        workers=args.workers,
    )
    extractor = LandmarkExtractor(config=cfg)

    extractor.cache_dataset(
        shard_idx=args.shard_idx,
        num_shards=args.num_shards,
    )