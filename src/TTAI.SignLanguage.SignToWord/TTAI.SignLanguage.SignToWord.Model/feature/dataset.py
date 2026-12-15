import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from configuration.config import ASLConfig


class ASLCitizenDataset(Dataset):
    """PyTorch Dataset with in-RAM preloading, float32 augmentations, and wrist-centered hand features."""

    def __init__(
        self,
        df: pd.DataFrame,
        label_to_idx: Dict[str, int],
        config: ASLConfig = ASLConfig(),
        is_train: bool = False,
        preload: bool = True,
    ):
        self.cfg = config
        self.is_train = is_train
        self.preload = preload
        self.samples: List[Tuple[Path, int]] = []
        self._ram_cache: Dict[Path, np.ndarray] = {}

        # Single bulk directory scan instead of calling .exists() per row
        available_files = {
            entry.name
            for entry in os.scandir(self.cfg.CACHE_DIR)
            if entry.is_file() and entry.name.endswith(".npy")
        }

        video_stems = [Path(v).stem for v in df[self.cfg.VIDEO_COL]]
        labels = df[self.cfg.LABEL_COL].tolist()

        for stem, label_str in zip(video_stems, labels):
            fname = f"{stem}.npy"
            if fname in available_files:
                self.samples.append((self.cfg.CACHE_DIR / fname, label_to_idx[label_str]))

        if self.preload:
            self._preload_to_ram()

    def _preload_to_ram(self) -> None:
        """Loads all unique .npy landmark arrays into system RAM once as float32."""
        unique_paths = sorted({path for path, _ in self.samples})
        split_name = "train" if self.is_train else "val/test"

        for path in tqdm(unique_paths, desc=f"Preloading {split_name} .npy to RAM", leave=False):
            self._ram_cache[path] = np.load(path).astype(np.float32, copy=False)

    def __len__(self) -> int:
        return len(self.samples)

    def _speed_warp(self, kp: np.ndarray) -> np.ndarray:
        """Randomly stretches or compresses active signing frames (0.8x to 1.25x speed)."""
        valid_frames = np.flatnonzero(np.abs(kp).sum(axis=(1, 2)) > 0)
        if len(valid_frames) < 8:
            return kp

        active_len = int(valid_frames[-1]) + 1
        speed_factor = random.uniform(0.8, 1.25)
        new_len = max(4, min(self.cfg.SEQ_LEN, int(round(active_len * speed_factor))))

        if new_len == active_len:
            return kp

        indices = np.linspace(0, active_len - 1, new_len).astype(np.int64)
        warped = np.zeros_like(kp)
        warped[:new_len] = kp[indices]
        return warped

    def _augment(self, kp: np.ndarray) -> np.ndarray:
        # Temporal Speed Warping
        if random.random() < 0.5:
            kp = self._speed_warp(kp)

        # Hand & Upper-Body Mirroring (flip X and swap Left/Right Pose + Hands)
        if random.random() < 0.5:
            kp[..., 0] = -kp[..., 0]
            # Swap left/right shoulders (1,2), elbows (3,4), and pose wrists (5,6)
            kp[:, [1, 2, 3, 4, 5, 6], :] = kp[:, [2, 1, 4, 3, 6, 5], :]
            
            lh_slice = slice(self.cfg.LH_START, self.cfg.LH_START + 21)
            rh_slice = slice(self.cfg.RH_START, self.cfg.RH_START + 21)
            lh_copy = kp[:, lh_slice, :].copy()
            kp[:, lh_slice, :] = kp[:, rh_slice, :]
            kp[:, rh_slice, :] = lh_copy

        # 2D Affine Rotation & Scaling (explicit float32 scalars prevent float64 upcast)
        if random.random() < 0.7:
            angle = random.uniform(-0.2617994, 0.2617994)  # [-15, +15] degrees in radians
            scale = random.uniform(0.85, 1.15)
            c = np.float32(np.cos(angle) * scale)
            s = np.float32(np.sin(angle) * scale)
            x = kp[..., 0].copy()
            y = kp[..., 1]
            kp[..., 0] = c * x - s * y
            kp[..., 1] = s * x + c * y

        # Temporal Masking (zero out a contiguous 6-frame block)
        if random.random() < 0.5:
            start = random.randint(0, self.cfg.SEQ_LEN - 7)
            kp[start : start + 6] = 0.0

        # Gaussian Jitter (applied only to valid non-zero detections)
        if random.random() < 0.5:
            valid_mask = (np.abs(kp).sum(axis=-1, keepdims=True) > 0).astype(np.float32)
            noise = np.random.normal(0.0, 0.005, size=kp.shape).astype(np.float32)
            kp = (kp + noise) * valid_mask

        return kp

    @staticmethod
    def compute_features(kp: np.ndarray, cfg: ASLConfig = ASLConfig()) -> np.ndarray:
        kp = kp.astype(np.float32, copy=False)
        T = cfg.SEQ_LEN

        valid_p = np.abs(kp).sum(axis=-1, keepdims=True) > 0

        vel = np.zeros_like(kp)
        valid_v = valid_p[1:] & valid_p[:-1]
        vel[1:] = (kp[1:] - kp[:-1]) * valid_v

        acc = np.zeros_like(kp)
        valid_a = valid_v[1:] & valid_v[:-1]
        acc[2:] = (vel[2:] - vel[1:-1]) * valid_a

        global_features = np.concatenate([kp, vel, acc], axis=-1).reshape(T, -1)

        lh = kp[:, cfg.LH_START : cfg.LH_START + 21, :]
        rh = kp[:, cfg.RH_START : cfg.RH_START + 21, :]

        lh_local = np.where(np.abs(lh).sum(axis=-1, keepdims=True) > 0, lh - lh[:, 0:1, :], 0.0)
        rh_local = np.where(np.abs(rh).sum(axis=-1, keepdims=True) > 0, rh - rh[:, 0:1, :], 0.0)

        local_hand_features = np.concatenate([lh_local, rh_local], axis=1).reshape(T, -1)
        return np.concatenate([global_features, local_hand_features], axis=-1)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        cache_path, label = self.samples[idx]

        if self.preload:
            # .copy() ensures training augmentations never modify the cached RAM array
            kp = self._ram_cache[cache_path].copy()
        else:
            kp = np.load(cache_path).astype(np.float32)

        if self.is_train:
            kp = self._augment(kp)

        features = self.compute_features(kp, self.cfg)
        return torch.from_numpy(features), torch.tensor(label, dtype=torch.long)
