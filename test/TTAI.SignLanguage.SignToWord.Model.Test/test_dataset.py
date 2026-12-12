import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from config import ASLConfig
# Update 'dataset' below if your ASLCitizenDataset class is in a differently named file (e.g., 'data')
from dataset import ASLCitizenDataset


def run_dataset_tests():
    print("Running ASLCitizenDataset tests...\n")

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)

        cfg = ASLConfig()
        cfg.CACHE_DIR = tmp_path

        # Verify config dimensions match the (64, 49, 3) -> (64, 567) expectations
        assert cfg.SEQ_LEN == 64, f"Expected SEQ_LEN=64, got {cfg.SEQ_LEN}"
        assert cfg.LH_START + 21 <= 49, f"LH_START ({cfg.LH_START}) + 21 exceeds 49 landmarks"
        assert cfg.RH_START + 21 <= 49, f"RH_START ({cfg.RH_START}) + 21 exceeds 49 landmarks"

        # Test the standalone static method compute_features() directly
        dummy_kp = np.zeros((cfg.SEQ_LEN, 49, 3), dtype=np.float32)
        dummy_kp[:30] = np.random.uniform(-0.5, 0.5, size=(30, 49, 3)).astype(np.float32)
        # Inject a 3-frame landmark dropout in the middle (frames 10, 11, 12)
        dummy_kp[10:13] = 0.0

        static_features = ASLCitizenDataset.compute_features(dummy_kp, cfg)
        assert isinstance(static_features, np.ndarray), "compute_features must return a numpy array"
        assert static_features.shape == (64, 567), f"Expected (64, 567), got {static_features.shape}"

        # Verify spike-masking: frame 13 (right after dropout at 10..12) must have zero velocity & acceleration
        # Global block layout per landmark is [px, py, pz, vx, vy, vz, ax, ay, az] -> (64, 49, 9)
        global_block = static_features[:, :441].reshape(64, 49, 9)
        vel_frame_13 = global_block[13, :, 3:6]
        acc_frame_13 = global_block[13, :, 6:9]
        acc_frame_14 = global_block[14, :, 6:9]

        assert np.allclose(vel_frame_13, 0.0), "Spike mask failed: velocity on frame 13 should be 0!"
        assert np.allclose(acc_frame_13, 0.0), "Spike mask failed: acceleration on frame 13 should be 0!"
        assert np.allclose(acc_frame_14, 0.0), "Spike mask failed: acceleration on frame 14 should be 0!"

        # Verify wrist-centered local hands have (0, 0, 0) at each hand's wrist (index 0 of each hand)
        local_hands = static_features[:, 441:].reshape(64, 42, 3)
        assert np.allclose(local_hands[:, 0, :], 0.0), "Left wrist local coords must be (0, 0, 0)"
        assert np.allclose(local_hands[:, 21, :], 0.0), "Right wrist local coords must be (0, 0, 0)"

        print("[PASS] Static method compute_features() verified (shape, spike-masking, wrist-centering).")

        # Create dummy .npy cache files and DataFrame to test Dataset & DataLoader
        sample_names = ["vid_01.mp4", "vid_02.mp4", "vid_03.mp4", "vid_04.mp4"]
        labels = ["hello", "thanks", "hello", "please"]
        label_to_idx = {"hello": 0, "thanks": 1, "please": 2}

        for name in sample_names:
            stem = Path(name).stem
            kp = np.zeros((cfg.SEQ_LEN, 49, 3), dtype=np.float32)
            kp[:40] = np.random.uniform(-0.5, 0.5, size=(40, 49, 3)).astype(np.float32)
            np.save(tmp_path / f"{stem}.npy", kp)

        # Include one missing file row to ensure __init__ skips non-cached videos cleanly
        df = pd.DataFrame({
            cfg.VIDEO_COL: sample_names + ["missing_vid.mp4"],
            cfg.LABEL_COL: labels + ["hello"],
        })

        # Test Validation Mode (is_train=False -> deterministic, no augmentations)
        val_ds = ASLCitizenDataset(df=df, label_to_idx=label_to_idx, config=cfg, is_train=False)
        assert len(val_ds) == 4, f"Expected 4 samples, got {len(val_ds)}"

        x_val, y_val = val_ds[0]
        assert isinstance(x_val, torch.Tensor) and x_val.dtype == torch.float32
        assert isinstance(y_val, torch.Tensor) and y_val.dtype == torch.long
        assert x_val.shape == (64, 567), f"Expected (64, 567), got {x_val.shape}"
        assert not torch.isnan(x_val).any() and not torch.isinf(x_val).any()

        print("[PASS] Validation dataset mode verified.")

        # Test Training Mode (is_train=True -> exercises all random augmentations)
        train_ds = ASLCitizenDataset(df=df, label_to_idx=label_to_idx, config=cfg, is_train=True)
        for i in range(12):
            x_tr, y_tr = train_ds[i % len(train_ds)]
            assert x_tr.shape == (64, 567), f"Train shape mismatch on iter {i}: {x_tr.shape}"
            assert not torch.isnan(x_tr).any() and not torch.isinf(x_tr).any()

        print("[PASS] Training augmentation pipeline verified across 12 randomized passes.")

        # Test PyTorch DataLoader Batching
        loader = DataLoader(train_ds, batch_size=2, shuffle=True)
        batch_x, batch_y = next(iter(loader))
        assert batch_x.shape == (2, 64, 567), f"Expected batch shape (2, 64, 567), got {batch_x.shape}"
        assert batch_y.shape == (2,), f"Expected batch label shape (2,), got {batch_y.shape}"

        print("[PASS] PyTorch DataLoader batching verified.")

    print("\nAll tests passed successfully! ASLCitizenDataset is ready.")


if __name__ == "__main__":
    run_dataset_tests()


