import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from configuration.config import SLConfig

# Standard 21-point MediaPipe Hand skeleton parent-to-child connections (20 bones per hand)
HAND_BONE_PAIRS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),         # Thumb: wrist -> CMC -> MCP -> IP -> TIP
    (0, 5), (5, 6), (6, 7), (7, 8),         # Index: wrist -> MCP -> PIP -> DIP -> TIP
    (0, 9), (9, 10), (10, 11), (11, 12),    # Middle: wrist -> MCP -> PIP -> DIP -> TIP
    (0, 13), (13, 14), (14, 15), (15, 16),  # Ring: wrist -> MCP -> PIP -> DIP -> TIP
    (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky: wrist -> MCP -> PIP -> DIP -> TIP
)
HAND_BONE_PARENTS = np.array([p for p, _ in HAND_BONE_PAIRS], dtype=np.int64)
HAND_BONE_CHILDREN = np.array([c for _, c in HAND_BONE_PAIRS], dtype=np.int64)


class FeatureDataset(Dataset):
    """PyTorch Dataset with in-RAM preloading, augmentations, palm-scaled hands, and bone vectors."""

    def __init__(
        self,
        df: pd.DataFrame,
        label_to_idx: Dict[str, int],
        config: SLConfig | None = None,
        is_train: bool = False,
        preload: bool = True,
    ):
        self.cfg = config or SLConfig()
        self.is_train = is_train
        self.preload = preload
        self.samples: List[Tuple[Path, int]] = []
        self._ram_cache: Dict[Path, np.ndarray] = {}

        # Single bulk directory scan instead of calling .exists() per row
        with os.scandir(self.cfg.CACHE_DIR) as entries:
            available_files = {
                entry.name
                for entry in entries
                if entry.is_file() and entry.name.endswith(".npy")
            }

        for row_video, label_str in zip(df[self.cfg.VIDEO_COL], df[self.cfg.LABEL_COL]):
            if pd.isna(row_video) or pd.isna(label_str):
                continue
            video_name = str(row_video).strip()
            if not video_name or label_str not in label_to_idx:
                continue
            fname = f"{Path(video_name).stem}.npy"
            if fname in available_files:
                self.samples.append((self.cfg.CACHE_DIR / fname, label_to_idx[label_str]))

        if self.preload:
            self._preload_to_ram()

    def _preload_to_ram(self) -> None:
        """Loads all unique .npy landmark arrays into system RAM once as float32."""
        unique_paths = sorted({path for path, _ in self.samples})
        split_name = "train" if self.is_train else "val/test"

        for path in tqdm(unique_paths, desc=f"Preloading {split_name} .npy to RAM", leave=False):
            self._ram_cache[path] = np.load(path, allow_pickle=False).astype(np.float32, copy=False)

    def __len__(self) -> int:
        return len(self.samples)

    def _speed_warp(self, kp: np.ndarray) -> np.ndarray:
        """Randomly stretches or compresses active signing frames (0.8x to 1.25x duration)."""
        valid_frames = np.flatnonzero(np.abs(kp).sum(axis=(1, 2)) > 0)
        if len(valid_frames) < 8:
            return kp

        seq_len = kp.shape[0]
        active_len = int(valid_frames[-1]) + 1
        speed_factor = random.uniform(0.8, 1.25)
        target_len = max(4, int(round(active_len * speed_factor)))

        if target_len == active_len and active_len <= seq_len:
            return kp

        # Valid-aware linear interpolation avoids frame-duplication velocity spikes
        indices = np.linspace(0, active_len - 1, target_len)
        idx_low = np.floor(indices).astype(np.int32)
        idx_high = np.ceil(indices).astype(np.int32)
        alpha = (indices - idx_low)[:, None, None].astype(np.float32)

        low_pts = kp[idx_low]
        high_pts = kp[idx_high]
        low_valid = np.any(low_pts != 0.0, axis=-1, keepdims=True)
        high_valid = np.any(high_pts != 0.0, axis=-1, keepdims=True)
        both_valid = low_valid & high_valid

        interp = (np.float32(1.0) - alpha) * low_pts + alpha * high_pts
        nearest = np.where(alpha < 0.5, low_pts, high_pts)
        resampled = np.where(both_valid, interp, nearest).astype(np.float32)

        if target_len > seq_len:
            start = random.randint(0, target_len - seq_len)
            return resampled[start : start + seq_len]

        warped = np.zeros_like(kp)
        warped[:target_len] = resampled
        return warped

    def _augment(self, kp: np.ndarray) -> np.ndarray:
        # Temporal Speed Warping
        if random.random() < 0.5:
            kp = self._speed_warp(kp)

        # Hand & Upper-Body Mirroring in [0, 1] space (keep undetected 0s as 0.0)
        if random.random() < 0.5:
            valid_mask = np.abs(kp).sum(axis=-1) > 0
            kp[..., 0] = np.where(valid_mask, np.float32(1.0) - kp[..., 0], np.float32(0.0))

            # Swap left/right shoulders (1,2), elbows (3,4), and pose wrists (5,6)
            kp[:, [1, 2, 3, 4, 5, 6], :] = kp[:, [2, 1, 4, 3, 6, 5], :]

            lh_slice = slice(self.cfg.LH_START, self.cfg.LH_START + 21)
            rh_slice = slice(self.cfg.RH_START, self.cfg.RH_START + 21)
            lh_copy = kp[:, lh_slice, :].copy()
            kp[:, lh_slice, :] = kp[:, rh_slice, :]
            kp[:, rh_slice, :] = lh_copy

        # 2D Affine Rotation & Scaling around signer's nose center (fallback to frame center)
        if random.random() < 0.7:
            valid_mask = np.abs(kp).sum(axis=-1) > 0
            nose_xy = kp[:, self.cfg.NOSE_IDX, :2]
            nose_valid = np.abs(nose_xy).sum(axis=-1) > 0
            if np.any(nose_valid):
                center = nose_xy[nose_valid].mean(axis=0).astype(np.float32)
            else:
                center = np.array([0.5, 0.5], dtype=np.float32)

            angle = random.uniform(-0.2617994, 0.2617994)  # [-15, +15] degrees in radians
            scale = random.uniform(0.85, 1.15)
            c = np.float32(np.cos(angle) * scale)
            s = np.float32(np.sin(angle) * scale)

            dx = kp[..., 0] - center[0]
            dy = kp[..., 1] - center[1]
            new_x = center[0] + c * dx - s * dy
            new_y = center[1] + s * dx + c * dy
            kp[..., 0] = np.where(valid_mask, new_x, np.float32(0.0))
            kp[..., 1] = np.where(valid_mask, new_y, np.float32(0.0))
            kp[..., 2] = np.where(valid_mask, kp[..., 2] * np.float32(scale), np.float32(0.0))

        # Temporal Masking (zero out a contiguous 6-frame block within active frames)
        valid_frames = np.flatnonzero(np.abs(kp).sum(axis=(1, 2)) > 0)
        if len(valid_frames) > 8 and random.random() < 0.5:
            active_end = int(valid_frames[-1]) + 1
            mask_len = min(6, active_end - 1)
            start = random.randint(0, active_end - mask_len)
            kp[start : start + mask_len] = 0.0

        # Gaussian Jitter (applied only to valid non-zero detections; uses torch RNG for worker safety)
        if random.random() < 0.5:
            valid_mask = (np.abs(kp).sum(axis=-1, keepdims=True) > 0).astype(np.float32)
            noise = torch.randn(kp.shape, dtype=torch.float32).numpy() * np.float32(0.005)
            kp = (kp + noise) * valid_mask

        return kp

    @staticmethod
    def _normalize_body_relative(
        kp: np.ndarray, cfg: SLConfig
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Center valid landmarks on the nose and scale by median shoulder width."""
        kp = kp.astype(np.float32, copy=False)
        valid = np.any(kp != 0.0, axis=-1)
        nose_valid = valid[:, cfg.NOSE_IDX]
        shoulders_valid = valid[:, cfg.L_SHOULDER_IDX] & valid[:, cfg.R_SHOULDER_IDX]
        anchor_valid = nose_valid | shoulders_valid

        if not np.any(anchor_valid):
            return kp.copy(), valid

        anchors = np.zeros((kp.shape[0], 3), dtype=np.float32)
        anchors[nose_valid] = kp[nose_valid, cfg.NOSE_IDX]
        shoulder_fallback = ~nose_valid & shoulders_valid
        anchors[shoulder_fallback] = (
            kp[shoulder_fallback, cfg.L_SHOULDER_IDX]
            + kp[shoulder_fallback, cfg.R_SHOULDER_IDX]
        ) * np.float32(0.5)
        anchors[~anchor_valid] = np.median(anchors[anchor_valid], axis=0)

        shoulder_widths = np.linalg.norm(
            kp[shoulders_valid, cfg.L_SHOULDER_IDX]
            - kp[shoulders_valid, cfg.R_SHOULDER_IDX],
            axis=-1,
        )
        scale = np.median(shoulder_widths) if shoulder_widths.size else np.float32(1.0)
        scale = max(float(scale), 1e-6)

        normalized = np.zeros_like(kp)
        normalized[valid] = ((kp - anchors[:, None, :]) / scale)[valid]
        return normalized, valid
    
    @staticmethod
    def _extract_hand_shape_and_bones(
        hand_kp: np.ndarray, hand_valid: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Computes palm-size-normalized wrist-centered joints (T, 21, 3) and bone vectors (T, 20, 3)."""
        zero32 = np.float32(0.0)
        wrist_valid = hand_valid[:, 0:1, :]
        joint_valid = hand_valid & wrist_valid

        # Center on wrist (index 0)
        local_joints = np.where(joint_valid, hand_kp - hand_kp[:, 0:1, :], zero32)

        # Normalize per frame by palm size (wrist [0] -> middle finger MCP) for depth invariance
        mid_mcp_valid = joint_valid[:, 9, 0]
        palm_len = np.linalg.norm(local_joints[:, 9, :], axis=-1)  # (T,)
        valid_palms = mid_mcp_valid & (palm_len > 1e-4)
        fallback_scale = np.median(palm_len[valid_palms]) if np.any(valid_palms) else np.float32(1.0)
        palm_scale = np.where(valid_palms, palm_len, fallback_scale).astype(np.float32)
        palm_scale = np.maximum(palm_scale, np.float32(1e-4))[:, None, None]

        local_joints = np.where(joint_valid, local_joints / palm_scale, zero32)

        # Compute 20 directed finger bone vectors (child - parent) from palm-scaled joints
        parent_pts = local_joints[:, HAND_BONE_PARENTS, :]
        child_pts = local_joints[:, HAND_BONE_CHILDREN, :]
        bone_valid = joint_valid[:, HAND_BONE_PARENTS, :] & joint_valid[:, HAND_BONE_CHILDREN, :]
        bones = np.where(bone_valid, child_pts - parent_pts, zero32)

        return local_joints.astype(np.float32), bones.astype(np.float32)

    @staticmethod
    def compute_features(kp: np.ndarray, cfg: SLConfig | None = None) -> np.ndarray:
        cfg = cfg or SLConfig()
        kp, valid_p = FeatureDataset._normalize_body_relative(kp, cfg)
        T = kp.shape[0]

        valid_p = valid_p[..., None]
        vel = np.zeros_like(kp)
        if T > 1:
            valid_v = valid_p[1:] & valid_p[:-1]
            vel[1:] = (kp[1:] - kp[:-1]) * valid_v

        acc = np.zeros_like(kp)
        if T > 2:
            valid_a = valid_p[2:] & valid_p[1:-1] & valid_p[:-2]
            acc[2:] = (vel[2:] - vel[1:-1]) * valid_a

        # (T, 49 * 9) = (T, 441)
        global_features = np.concatenate([kp, vel, acc], axis=-1).reshape(T, -1)

        lh = kp[:, cfg.LH_START : cfg.LH_START + 21, :]
        rh = kp[:, cfg.RH_START : cfg.RH_START + 21, :]
        lh_valid = valid_p[:, cfg.LH_START : cfg.LH_START + 21, :]
        rh_valid = valid_p[:, cfg.RH_START : cfg.RH_START + 21, :]

        lh_local, lh_bones = FeatureDataset._extract_hand_shape_and_bones(lh, lh_valid)
        rh_local, rh_bones = FeatureDataset._extract_hand_shape_and_bones(rh, rh_valid)

        # (T, 42 * 3) = (T, 126) and (T, 40 * 3) = (T, 120) -> Total: 687 features
        local_hand_features = np.concatenate([lh_local, rh_local], axis=1).reshape(T, -1)
        bone_features = np.concatenate([lh_bones, rh_bones], axis=1).reshape(T, -1)
        return np.concatenate([global_features, local_hand_features, bone_features], axis=-1)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        cache_path, label = self.samples[idx]

        if self.preload:
            # .copy() ensures training augmentations never modify the cached RAM array
            kp = self._ram_cache[cache_path].copy()
        else:
            kp = np.load(cache_path, allow_pickle=False).astype(np.float32)

        if self.is_train:
            kp = self._augment(kp)

        features = self.compute_features(kp, self.cfg)
        return torch.from_numpy(features), torch.tensor(label, dtype=torch.long)

