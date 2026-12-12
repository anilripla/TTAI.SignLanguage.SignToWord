from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from config import ASLConfig, Landmark
# Update 'dataset' if your ASLCitizenDataset class is in a differently named file
from dataset import ASLCitizenDataset


class SampleVisualizer:
    """Visualizes clean landmark circles on the frame with compact, transparent top-left telemetry text."""

    # High-contrast, distinct BGR colors so multiple landmarks never clash
    DISTINCT_PALETTE: List[Tuple[int, int, int]] = [
        (0, 255, 0),      # Bright Green
        (0, 255, 255),    # Yellow
        (255, 200, 0),    # Cyan / Sky Blue
        (255, 0, 255),    # Magenta
        (0, 140, 255),    # Vivid Orange
        (180, 105, 255),  # Hot Pink
        (255, 255, 255),  # White
        (127, 255, 0),    # Spring Green
        (255, 100, 100),  # Periwinkle Blue
        (50, 205, 154),   # Yellow-Green
    ]

    def __init__(self, config: ASLConfig = ASLConfig()):
        self.cfg = config

    def _get_landmark_color(self, lm_idx: int) -> Tuple[int, int, int]:
        """Assigns a deterministic, distinct BGR color to any landmark index (0..48)."""
        palette_idx = (lm_idx * 7) % len(self.DISTINCT_PALETTE)
        return self.DISTINCT_PALETTE[palette_idx]

    def compute_motion(self, kp_seq: np.ndarray):
        """Uses ASLCitizenDataset.compute_features to compute spike-masked velocity and acceleration."""
        T = kp_seq.shape[0]
        if T != self.cfg.SEQ_LEN:
            indices = np.linspace(0, T - 1, self.cfg.SEQ_LEN).astype(int)
            seq_kp = kp_seq[indices]
        else:
            seq_kp = kp_seq

        features = ASLCitizenDataset.compute_features(seq_kp, self.cfg)  # (SEQ_LEN, 567)
        global_size = self.cfg.NUM_LANDMARKS * 3 * 3
        global_block = features[:, :global_size].reshape(self.cfg.SEQ_LEN, self.cfg.NUM_LANDMARKS, 3, 3)

        pos = global_block[..., 0]  # (SEQ_LEN, 49, 3)
        vel = global_block[..., 1]  # (SEQ_LEN, 49, 3)
        acc = global_block[..., 2]  # (SEQ_LEN, 49, 3)
        return pos, vel, acc

    def _put_outlined_text(
        self,
        frame: np.ndarray,
        text: str,
        org: Tuple[int, int],
        color: Tuple[int, int, int],
        scale: float = 0.42,
        thickness: int = 1,
    ):
        """Draws crisp, single-pass text with no ghosting."""
        cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)

    def _draw_left_hud(
        self,
        frame: np.ndarray,
        header: str,
        entries: List[Tuple[Tuple[int, int, int], List[str]]],
    ):
        """Renders compact, background-free telemetry lines starting at the top-left corner."""
        margin_x = 10
        cursor_y = 22
        line_height = 16
        block_gap = 6

        # Frame Header
        self._put_outlined_text(frame, header, (margin_x, cursor_y), (255, 255, 255), scale=0.55, thickness=1)
        cursor_y += 20

        # Draw each landmark's 3 compact lines (POS, VEL, ACC) in its matching circle color
        for color, lines in entries:
            for line in lines:
                self._put_outlined_text(frame, line, (margin_x, cursor_y), color, scale=0.42, thickness=1)
                cursor_y += line_height
            cursor_y += block_gap

    def visualize_sample_frames(
        self,
        video_path: Path,
        output_image_path: Path,
        num_samples: int = 5,
        raw_kp: Optional[np.ndarray] = None,
        landmarks_to_display: Optional[List[Landmark]] = None,
    ):
        """Saves a contact sheet with colored landmark circles and compact transparent top-left text."""
        if raw_kp is None or raw_kp.shape[0] == 0:
            raise ValueError("raw_kp must be a non-empty (T, 49, 3) numpy array.")

        _, vel, acc = self.compute_motion(raw_kp)

        cap = cv2.VideoCapture(str(video_path))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        T = min(total_frames, raw_kp.shape[0])
        if T <= 0:
            cap.release()
            raise ValueError(f"Could not read frames from {video_path}")

        sample_indices = np.linspace(0, T - 1, num_samples).astype(int)
        landmarks_to_display = landmarks_to_display or list(Landmark)

        panels = []
        for idx in sample_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            if not ret:
                continue

            h, w, _ = frame.shape
            seq_idx = int(round((idx / max(1, T - 1)) * (self.cfg.SEQ_LEN - 1)))

            hud_entries = []
            for lm in landmarks_to_display:
                lm_idx = int(lm)
                color = self._get_landmark_color(lm_idx)
                x, y, z = raw_kp[idx, lm_idx]

                # Draw ONLY the colored circle on the landmark position
                if x > 0.0 and y > 0.0:
                    cx, cy = int(x * w), int(y * h)
                    cv2.circle(frame, (cx, cy), 7, (0, 0, 0), 2)
                    cv2.circle(frame, (cx, cy), 5, color, -1)

                # Compact 3-line telemetry (no separate name header, no HUD circle dot)
                vx, vy, vz = vel[seq_idx, lm_idx]
                ax, ay, az = acc[seq_idx, lm_idx]

                lines = [
                    f"{lm.name} POS: ({x:.3f}, {y:.3f}, {z:.3f})",
                    f"{lm.name} VEL: ({vx:+.3f}, {vy:+.3f}, {vz:+.3f})",
                    f"{lm.name} ACC: ({ax:+.3f}, {ay:+.3f}, {az:+.3f})",
                ]
                hud_entries.append((color, lines))

            # Render transparent text stack on the top-left
            self._draw_left_hud(
                frame=frame,
                header=f"Frame {idx}/{T - 1}",
                entries=hud_entries,
            )
            panels.append(frame)

        cap.release()

        if panels:
            contact_sheet = np.hstack(panels)
            cv2.imwrite(str(output_image_path), contact_sheet)
            print(f"Saved contact sheet to {output_image_path}")

    def _draw_left_hud(
        self,
        frame: np.ndarray,
        header: str,
        entries: List[Tuple[Tuple[int, int, int], List[str]]],
    ):
        """Renders compact, background-free telemetry lines starting at the top-left corner."""
        margin_x = 10
        cursor_y = 22
        line_height = 16
        block_gap = 6

        # Frame Header
        self._put_outlined_text(frame, header, (margin_x, cursor_y), (255, 255, 255), scale=0.55, thickness=1)
        cursor_y += 20

        # Draw each landmark's 3 compact lines (POS, VEL, ACC) in its matching circle color
        for color, lines in entries:
            for line in lines:
                self._put_outlined_text(frame, line, (margin_x, cursor_y), color, scale=0.42, thickness=1)
                cursor_y += line_height
            cursor_y += block_gap

    def visualize_sample_frames(
        self,
        video_path: Path,
        output_image_path: Path,
        num_samples: int = 5,
        raw_kp: Optional[np.ndarray] = None,
        landmarks_to_display: Optional[List[Landmark]] = None,
    ):
        """Saves a contact sheet with colored landmark circles and compact transparent top-left text."""
        if raw_kp is None or raw_kp.shape[0] == 0:
            raise ValueError("raw_kp must be a non-empty (T, 49, 3) numpy array.")

        _, vel, acc = self.compute_motion(raw_kp)

        cap = cv2.VideoCapture(str(video_path))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        T = min(total_frames, raw_kp.shape[0])
        if T <= 0:
            cap.release()
            raise ValueError(f"Could not read frames from {video_path}")

        sample_indices = np.linspace(0, T - 1, num_samples).astype(int)
        landmarks_to_display = landmarks_to_display or list(Landmark)

        panels = []
        for idx in sample_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            if not ret:
                continue

            h, w, _ = frame.shape
            seq_idx = int(round((idx / max(1, T - 1)) * (self.cfg.SEQ_LEN - 1)))

            hud_entries = []
            for lm in landmarks_to_display:
                lm_idx = int(lm)
                color = self._get_landmark_color(lm_idx)
                x, y, z = raw_kp[idx, lm_idx]

                # Draw ONLY the colored circle on the landmark position
                if x > 0.0 and y > 0.0:
                    cx, cy = int(x * w), int(y * h)
                    cv2.circle(frame, (cx, cy), 7, (0, 0, 0), 2)
                    cv2.circle(frame, (cx, cy), 5, color, -1)

                # Compact 3-line telemetry (no separate name header, no HUD circle dot)
                vx, vy, vz = vel[seq_idx, lm_idx]
                ax, ay, az = acc[seq_idx, lm_idx]

                lines = [
                    f"{lm.name} POS: ({x:.3f}, {y:.3f}, {z:.3f})",
                    f"{lm.name} VEL: ({vx:+.3f}, {vy:+.3f}, {vz:+.3f})",
                    f"{lm.name} ACC: ({ax:+.3f}, {ay:+.3f}, {az:+.3f})",
                ]
                hud_entries.append((color, lines))

            # Render transparent text stack on the top-left
            self._draw_left_hud(
                frame=frame,
                header=f"Frame {idx}/{T - 1}",
                entries=hud_entries,
            )
            panels.append(frame)

        cap.release()

        if panels:
            contact_sheet = np.hstack(panels)
            cv2.imwrite(str(output_image_path), contact_sheet)
            print(f"Saved contact sheet to {output_image_path}")