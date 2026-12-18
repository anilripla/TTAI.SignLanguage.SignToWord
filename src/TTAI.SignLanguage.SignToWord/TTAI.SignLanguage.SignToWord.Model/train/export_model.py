import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

# Resolve TTAI.SignLanguage.SignToWord.Model root automatically regardless of working directory
MODEL_PROJ_ROOT = Path(__file__).resolve().parent.parent
if str(MODEL_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(MODEL_PROJ_ROOT))

from configuration.config import SLConfig
from train.model import SLNeuralNetwork


def export_all(checkpoint_dir: Path | None = None) -> tuple[Path, Path]:
    cfg = SLConfig()

    # Priority: explicit CLI argument -> ASL_CHECKPOINT_DIR env var -> local ./checkpoints folder
    if checkpoint_dir is None:
        env_dir = os.getenv("ASL_CHECKPOINT_DIR")
        checkpoint_dir = Path(env_dir) if env_dir else (MODEL_PROJ_ROOT / "checkpoints")

    ckpt_path = checkpoint_dir / "best_sign_model.pth"
    label_map_path = checkpoint_dir / "label_map.json"
    onnx_output_path = checkpoint_dir / "sign_model.onnx"
    ts_output_path = checkpoint_dir / "sign_model.pt"

    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Missing trained weights: {ckpt_path}\n"
            f"Place 'best_sign_model.pth' inside {checkpoint_dir}"
        )
    if not label_map_path.is_file():
        raise FileNotFoundError(
            f"Missing label map: {label_map_path}\n"
            f"Place 'label_map.json' inside {checkpoint_dir}"
        )

    with open(label_map_path, "r", encoding="utf-8") as f:
        label_to_idx = json.load(f)

    # 1. Rebuild architecture and load trained weights on CPU
    device = torch.device("cpu")
    model = SLNeuralNetwork(
        in_features=cfg.IN_FEATURES,
        num_classes=len(label_to_idx),
        hidden_dim=cfg.HIDDEN_DIM,
        dropout=0.0,
    ).to(device)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Loaded {ckpt_path.name} (Epoch {ckpt.get('epoch', 'N/A')}) | Params: {total_params:,}")

    # Dummy input matching [batch_size=1, seq_len=64, in_features=567]
    dummy_input = torch.randn(1, cfg.SEQ_LEN, cfg.IN_FEATURES, dtype=torch.float32)

    with torch.no_grad():
        pytorch_out = model(dummy_input).numpy()

    # 2. Export to TorchScript (.pt)
    traced_model = torch.jit.trace(model, dummy_input)
    traced_model = torch.jit.freeze(traced_model)
    traced_model.save(str(ts_output_path))

    with torch.no_grad():
        ts_out = traced_model(dummy_input).numpy()

    ts_diff = float(np.max(np.abs(pytorch_out - ts_out)))
    ts_mb = ts_output_path.stat().st_size / (1024 * 1024)
    print(f"[TorchScript] Saved -> {ts_output_path} ({ts_mb:.2f} MB) | Max diff: {ts_diff:.2e}")

    # 3. Export to ONNX (.onnx)
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_output_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["features"],
        output_names=["logits"],
        dynamic_axes={
            "features": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
        dynamo=False,
    )

    onnx_mb = onnx_output_path.stat().st_size / (1024 * 1024)
    print(f"[ONNX]        Saved -> {onnx_output_path} ({onnx_mb:.2f} MB)")

    print(f"\nInput shape : [batch_size, {cfg.SEQ_LEN}, {cfg.IN_FEATURES}] (float32)")
    print(f"Output shape: [batch_size, {len(label_to_idx)}] (float32 logits)")
    return onnx_output_path, ts_output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export trained SLNeuralNetwork to ONNX and TorchScript")
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Path to local checkpoints folder (defaults to <project_root>/checkpoints)",
    )
    args = parser.parse_args()

    export_all(checkpoint_dir=args.checkpoint_dir)
