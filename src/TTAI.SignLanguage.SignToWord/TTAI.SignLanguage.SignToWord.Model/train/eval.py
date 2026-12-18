import argparse
import json
import os
from collections import defaultdict

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from configuration.config import SLConfig
from feature.feature_dataset import FeatureDataset
from train.model import SLNeuralNetwork
from train.training_run import (
    compute_topk_accuracy,
    configure_hardware,
    mirror_feature_tensor,
)


@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    cfg: SLConfig,
    idx_to_label: dict[int, str],
    use_mirror_tta: bool = True,
) -> dict:
    model.eval()
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    top1_correct = 0.0
    top5_correct = 0.0
    total_samples = 0

    class_total = defaultdict(int)
    class_top1 = defaultdict(int)
    class_top5 = defaultdict(int)

    can_mirror_tta = use_mirror_tta and (cfg.IN_FEATURES == 687)

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits = model(x)
        if can_mirror_tta:
            logits_mir = model(mirror_feature_tensor(x, cfg))
            logits = 0.5 * (logits + logits_mir)

        loss = criterion(logits, y)

        batch_size = x.size(0)
        total_loss += loss.item() * batch_size
        c1, c5 = compute_topk_accuracy(logits, y, topk=(1, 5))
        top1_correct += c1
        top5_correct += c5
        total_samples += batch_size

        # Track per-class Top-1 and Top-5 accuracy
        _, top5_preds = logits.topk(min(5, logits.size(1)), dim=1)
        for i in range(batch_size):
            target_idx = int(y[i].item())
            preds_i = top5_preds[i].tolist()
            class_total[target_idx] += 1
            if preds_i[0] == target_idx:
                class_top1[target_idx] += 1
            if target_idx in preds_i:
                class_top5[target_idx] += 1

    per_class_stats = []
    for class_idx, count in class_total.items():
        per_class_stats.append({
            "gloss": idx_to_label[class_idx],
            "samples": count,
            "top1_acc": round((class_top1[class_idx] / count) * 100.0, 2),
            "top5_acc": round((class_top5[class_idx] / count) * 100.0, 2),
        })

    per_class_stats.sort(key=lambda item: (item["top1_acc"], -item["samples"]))

    return {
        "total_samples": total_samples,
        "loss": total_loss / max(1, total_samples),
        "top1_acc": (top1_correct / max(1, total_samples)) * 100.0,
        "top5_acc": (top5_correct / max(1, total_samples)) * 100.0,
        "macro_top1_acc": (
            sum(c["top1_acc"] for c in per_class_stats) / max(1, len(per_class_stats))
        ),
        "per_class": per_class_stats,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate SLNeuralNetwork on test/val split.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(SLConfig.CHECKPOINT_DIR / "best_sign_model.pth"),
        help="Path to best_sign_model.pth",
    )
    parser.add_argument(
        "--label-map",
        type=str,
        default=str(SLConfig.CHECKPOINT_DIR / "label_map.json"),
        help="Path to label_map.json saved during training",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test.csv",
        help="Split CSV filename inside SPLITS_DIR (e.g. test.csv or val.csv)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Evaluation batch size",
    )
    args = parser.parse_args()

    cfg = SLConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.isfile(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    if not os.path.isfile(args.label_map):
        raise FileNotFoundError(f"Label map not found: {args.label_map}")

    with open(args.label_map, "r", encoding="utf-8") as f:
        raw_map = json.load(f)

    first_val = next(iter(raw_map.values()))
    if isinstance(first_val, str):
        idx_to_label = {int(k): v for k, v in raw_map.items()}
        label_to_idx = {v: int(k) for k, v in raw_map.items()}
    else:
        label_to_idx = {k: int(v) for k, v in raw_map.items()}
        idx_to_label = {int(v): k for k, v in raw_map.items()}

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    in_features = int(ckpt.get("in_features", cfg.IN_FEATURES))
    hidden_dim = int(ckpt.get("hidden_dim", cfg.HIDDEN_DIM))
    num_classes = int(ckpt.get("num_classes", len(label_to_idx)))

    if in_features != cfg.IN_FEATURES:
        raise RuntimeError(
            f"Feature dimension mismatch: checkpoint expects {in_features}, "
            f"but SLConfig.IN_FEATURES is {cfg.IN_FEATURES}."
        )

    model = SLNeuralNetwork(
        in_features=in_features,
        num_classes=num_classes,
        hidden_dim=hidden_dim,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    split_path = cfg.SPLITS_DIR / args.split
    if not split_path.is_file():
        raise FileNotFoundError(f"Split file not found: {split_path}")

    eval_df = pd.read_csv(split_path)
    eval_df = eval_df.dropna(subset=[cfg.VIDEO_COL, cfg.LABEL_COL]).copy()
    eval_df[cfg.LABEL_COL] = eval_df[cfg.LABEL_COL].astype(str).str.strip()
    eval_df = eval_df[eval_df[cfg.LABEL_COL].isin(label_to_idx)].reset_index(drop=True)

    eval_dataset = FeatureDataset(
        df=eval_df,
        label_to_idx=label_to_idx,
        config=cfg,
        is_train=False,
        preload=True,
    )

    hw = configure_hardware(device, is_preloaded=True)
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=hw["num_workers"],
        pin_memory=hw["pin_memory"],
    )

    print(
        f"Evaluating {args.split} ({len(eval_dataset)} samples) | "
        f"Checkpoint Epoch: {ckpt.get('epoch', '?')} | IN: {in_features} | HIDDEN: {hidden_dim}"
    )

    single_metrics = evaluate_split(
        model, eval_loader, device, cfg, idx_to_label, use_mirror_tta=False
    )
    tta_metrics = evaluate_split(
        model, eval_loader, device, cfg, idx_to_label, use_mirror_tta=True
    )

    print("\n--- Evaluation Results ---")
    print(
        f"Single-Pass | Loss: {single_metrics['loss']:.4f} | "
        f"Top-1: {single_metrics['top1_acc']:.2f}% | Top-5: {single_metrics['top5_acc']:.2f}% | "
        f"Macro Top-1: {single_metrics['macro_top1_acc']:.2f}%"
    )
    print(
        f"Mirror TTA  | Loss: {tta_metrics['loss']:.4f} | "
        f"Top-1: {tta_metrics['top1_acc']:.2f}% | Top-5: {tta_metrics['top5_acc']:.2f}% | "
        f"Macro Top-1: {tta_metrics['macro_top1_acc']:.2f}%"
    )

    report_path = os.path.join(os.path.dirname(args.checkpoint), f"eval_report_{args.split}.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "split": args.split,
                "checkpoint": args.checkpoint,
                "single_pass": {k: v for k, v in single_metrics.items() if k != "per_class"},
                "mirror_tta": {k: v for k, v in tta_metrics.items() if k != "per_class"},
                "lowest_performing_classes": tta_metrics["per_class"][:50],
            },
            f,
            indent=2,
        )
    print(f"\nSaved detailed per-class report to: {report_path}")


if __name__ == "__main__":
    main()
