import os

# Silence C++ TensorFlow Lite, Abseil, and OpenCV/FFmpeg INFO/WARNING logs before any imports
os.environ["GLOG_minloglevel"] = "3"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["ABSL_MIN_LOG_LEVEL"] = "3"
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"
os.environ["OPENCV_FFMPEG_LOGLEVEL"] = "16"

import argparse
import pandas as pd
from config import ASLConfig
from extractor import KeypointExtractor


def parse_args():
    parser = argparse.ArgumentParser(description="Extract and cache ASL video keypoints.")
    parser.add_argument(
        "--shard",
        type=int,
        default=0,
        help="0-based index of this PC (default: 0).",
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=1,
        help="Total number of PCs splitting the dataset (default: 1).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of CPU worker processes (default: cfg.EXTRACT_WORKERS).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    cfg = ASLConfig()
    extractor = KeypointExtractor(config=cfg)

    # Sort CSV paths so every PC builds the exact same DataFrame order
    csv_files = sorted(cfg.SPLITS_DIR.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV split files found in {cfg.SPLITS_DIR.resolve()}")

    dfs = [pd.read_csv(f) for f in csv_files]
    full_df = pd.concat(dfs, ignore_index=True)

    extractor.cache_dataset(
        full_df,
        workers=args.workers,
        shard_idx=args.shard,
        num_shards=args.num_shards,
    )
