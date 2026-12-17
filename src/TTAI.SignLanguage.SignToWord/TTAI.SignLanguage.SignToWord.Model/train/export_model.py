import json
import os
import torch
from configuration.config import SLConfig
from model import SLNeuralNetwork


def export_models(
    checkpoint_path: str = "checkpoints/best_sign_model.pth",
    label_map_path: str = "checkpoints/label_map.json",
    output_dir: str = "exported",
    seq_len: int = 64,  # Adjust to match your typical frame sequence length
    export_onnx: bool = True,
    export_torchscript: bool = True,
):
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cpu")

    # Load config and label map to get exact input/output dimensions
    cfg = SLConfig()
    with open(label_map_path, "r", encoding="utf-8") as f:
        label_to_idx = json.load(f)

    # Rebuild model and load trained weights
    model = SLNeuralNetwork(
        in_features=cfg.IN_FEATURES,
        num_classes=len(label_to_idx),
        hidden_dim=cfg.HIDDEN_DIM,
        dropout=0.0,  # Disabled at inference
    )
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Create dummy input matching your model's expected shape
    # Common shape: (batch_size, seq_len, in_features) — swap axes if your model expects (B, C, T)
    dummy_input = torch.randn(1, seq_len, cfg.IN_FEATURES, device=device)

    # --- Export to ONNX ---
    if export_onnx:
        onnx_path = os.path.join(output_dir, "sign_model.onnx")
        torch.onnx.export(
            model,
            dummy_input,
            onnx_path,
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["keypoints"],
            output_names=["logits"],
            dynamic_axes={
                "keypoints": {0: "batch_size", 1: "seq_len"},
                "logits": {0: "batch_size"},
            },
        )
        print(f"Exported ONNX model to: {onnx_path}")

    # --- Export to TorchScript ---
    if export_torchscript:
        ts_path = os.path.join(output_dir, "sign_model_scripted.pt")
        # Try scripting first (preserves control flow), fall back to tracing
        try:
            scripted_model = torch.jit.script(model)
        except Exception:
            scripted_model = torch.jit.trace(model, dummy_input)
        scripted_model.save(ts_path)
        print(f"Exported TorchScript model to: {ts_path}")


if __name__ == "__main__":
    export_models()
