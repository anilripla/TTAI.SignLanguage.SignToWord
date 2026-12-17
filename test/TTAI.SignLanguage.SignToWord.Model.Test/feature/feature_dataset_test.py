import csv
import os
import sys
from itertools import islice
from pathlib import Path
from typing import Tuple

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configuration.config import SLConfig
from feature.feature_dataset import FeatureDataset


def get_nth_cached_npy(cache_dir: Path, n: int = 1) -> Path:
    """Fetches the n-th .npy file (1-based) from the cache directory without sorting."""
    if n < 1:
        raise ValueError("n must be >= 1")
    if not cache_dir.is_dir():
        raise FileNotFoundError(f"Cache directory does not exist: {cache_dir}")

    with os.scandir(cache_dir) as entries:
        npy_iter = (
            Path(entry.path)
            for entry in entries
            if entry.is_file() and entry.name.lower().endswith(".npy")
        )
        selected = next(islice(npy_iter, n - 1, n), None)

    if selected is None:
        raise IndexError(f"Could not find .npy #{n} in {cache_dir.resolve()}")
    return selected


def resolve_gloss_and_label(
    splits_dir: Path,
    npy_stem: str,
    video_col: str,
    label_col: str,
) -> Tuple[str, int, str]:
    """Resolves (gloss, label_idx, split_name) for a cached .npy stem without pandas or preloading."""
    train_csv = splits_dir / "train.csv"
    if not train_csv.is_file():
        raise FileNotFoundError(f"Training split CSV not found: {train_csv}")

    unique_train_glosses: set[str] = set()
    matched_gloss: str | None = None
    matched_split: str | None = None

    # Single streaming pass over train.csv to collect train classes (matching train.py)
    # and check whether the target video belongs to the train split.
    with train_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            gloss = row.get(label_col) or ""
            if not gloss:
                continue
            unique_train_glosses.add(gloss)
            if matched_gloss is None:
                video_name = row.get(video_col) or ""
                if os.path.splitext(os.path.basename(video_name))[0] == npy_stem:
                    matched_gloss = gloss
                    matched_split = "train.csv"

    # If not in train.csv, stream val.csv / test.csv and stop immediately on first match.
    if matched_gloss is None:
        for split_filename in ("val.csv", "test.csv"):
            split_path = splits_dir / split_filename
            if not split_path.is_file():
                continue
            with split_path.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    video_name = row.get(video_col) or ""
                    if os.path.splitext(os.path.basename(video_name))[0] == npy_stem:
                        gloss = row.get(label_col) or ""
                        if gloss:
                            matched_gloss = gloss
                            matched_split = split_filename
                        break
            if matched_gloss is not None:
                break

    if matched_gloss is None or matched_split is None:
        raise KeyError(f"Could not find video stem '{npy_stem}' in {splits_dir} CSVs")
    if matched_gloss not in unique_train_glosses:
        raise KeyError(f"Gloss '{matched_gloss}' from {matched_split} is not present in train.csv")

    # Alphabetical rank matches {label: idx for idx, label in enumerate(sorted(...))} in train.py
    label_idx = sum(1 for g in unique_train_glosses if g < matched_gloss)
    return matched_gloss, label_idx, matched_split


def main():
    cfg = SLConfig()

    # Pick a single cached .npy file by 1-based index
    npy_num = 1
    npy_path = get_nth_cached_npy(cfg.CACHE_DIR, n=npy_num)
    print(f"Selected .npy file (#{npy_num}): {npy_path.name}")

    # Resolve real gloss and exact label index from splits CSVs
    gloss, label_idx, split_name = resolve_gloss_and_label(
        splits_dir=cfg.SPLITS_DIR,
        npy_stem=npy_path.stem,
        video_col=cfg.VIDEO_COL,
        label_col=cfg.LABEL_COL,
    )
    print(f"Split: {split_name} | Gloss: '{gloss}' | Label index: {label_idx}")

    # Build a single-item FeatureDataset without scanning or preloading all of CACHE_DIR
    ds = FeatureDataset.__new__(FeatureDataset)
    ds.cfg = cfg
    ds.is_train = False
    ds.preload = False
    ds.samples = [(npy_path, label_idx)]
    ds._ram_cache = {}

    # Call __getitem__(0) -> (features_tensor, label_tensor)
    result = ds[0]
    features, label = result

    torch.set_printoptions(precision=4, sci_mode=False, edgeitems=3)

    print(f"Tensor shape: {tuple(features.shape)}, dtype: {features.dtype}")
    print(f"Label value:  {label.item()} ('{gloss}'), dtype: {label.dtype}")
    print("\n--- (Tensor, Label) tuple as string ---")
    print(str(result))


if __name__ == "__main__":
    main()
