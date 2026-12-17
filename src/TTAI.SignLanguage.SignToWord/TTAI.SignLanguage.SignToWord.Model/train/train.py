import json
import math
import os
import platform
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from configuration.config import SLConfig
from feature.feature_dataset import FeatureDataset
from train.model import SLNeuralNetwork


def seed_worker(worker_id: int) -> None:
    """Seeds Python random and NumPy RNGs uniquely per DataLoader worker."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def configure_hardware(device: torch.device, is_preloaded: bool = True) -> dict:
    is_windows = platform.system() == "Windows"

    if device.type == "cuda":
        # On GPU, fork() shares read-only preloaded RAM via copy-on-write;
        # on Windows (spawn), keep workers=0 when preloaded to avoid duplicating RAM.
        workers = 0 if (is_preloaded and is_windows) else 2
        return {"num_workers": workers, "pin_memory": True}

    physical_cores = max(1, (os.cpu_count() or 4) // 2)
    torch.set_num_threads(physical_cores)
    workers = 0 if (is_preloaded or is_windows) else 2
    return {"num_workers": workers, "pin_memory": False}


def get_cosine_schedule_with_warmup(optimizer, warmup_epochs: int, total_epochs: int):
    """Linearly warms up the learning rate, then decays smoothly via a cosine curve."""
    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))
        progress = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
        return max(1e-6, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def compute_topk_accuracy(logits: torch.Tensor, targets: torch.Tensor, topk=(1, 5)):
    """Computes Top-1 and Top-5 correct prediction counts for a batch."""
    num_classes = logits.size(1)
    maxk = min(max(topk), num_classes)
    _, pred = logits.topk(maxk, dim=1, largest=True, sorted=True)
    pred = pred.t()
    correct = pred.eq(targets.view(1, -1).expand_as(pred))

    results = []
    for k in topk:
        effective_k = min(k, num_classes)
        correct_k = correct[:effective_k].reshape(-1).float().sum(0).item()
        results.append(correct_k)
    return results


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, amp_dtype: torch.dtype = torch.float16):
    model.train()
    total_loss = 0.0
    top1_correct = 0.0
    top5_correct = 0.0
    total_samples = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits = model(x)
            loss = criterion(logits, y)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        batch_size = x.size(0)
        total_loss += loss.item() * batch_size
        c1, c5 = compute_topk_accuracy(logits, y, topk=(1, 5))
        top1_correct += c1
        top5_correct += c5
        total_samples += batch_size

    return (
        total_loss / total_samples,
        (top1_correct / total_samples) * 100.0,
        (top5_correct / total_samples) * 100.0,
    )


@torch.no_grad()
def validate(model, loader, criterion, device, amp_dtype: torch.dtype = torch.float16):
    model.eval()
    total_loss = 0.0
    top1_correct = 0.0
    top5_correct = 0.0
    total_samples = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits = model(x)
            loss = criterion(logits, y)

        batch_size = x.size(0)
        total_loss += loss.item() * batch_size
        c1, c5 = compute_topk_accuracy(logits, y, topk=(1, 5))
        top1_correct += c1
        top5_correct += c5
        total_samples += batch_size

    return (
        total_loss / total_samples,
        (top1_correct / total_samples) * 100.0,
        (top5_correct / total_samples) * 100.0,
    )


def fit(
    model: nn.Module,
    train_dataset,
    val_dataset,
    epochs: int = 80,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    warmup_epochs: int = 5,
    checkpoint_dir: str = "checkpoints",
    resume_path: str | None = None,
):
    os.makedirs(checkpoint_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    is_preloaded = getattr(train_dataset, "preload", False)
    hw = configure_hardware(device, is_preloaded=is_preloaded)

    use_bf16 = (device.type == "cuda") and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = (device.type == "cuda") and not use_bf16

    model.to(device)

    raw_model = model
    # Only compile on Ampere+ GPUs (compute capability >= 8.0); skips slow compile overhead on T4
    if device.type == "cuda" and platform.system() != "Windows":
        major, _ = torch.cuda.get_device_capability(device)
        if major >= 8:
            try:
                model = torch.compile(model)
            except Exception:
                pass

    use_persistent = hw["num_workers"] > 0
    worker_init = seed_worker if use_persistent else None
    loader_kwargs = {"prefetch_factor": 2} if use_persistent else {}

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=hw["num_workers"],
        pin_memory=hw["pin_memory"],
        persistent_workers=use_persistent,
        worker_init_fn=worker_init,
        drop_last=True,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=hw["num_workers"],
        pin_memory=hw["pin_memory"],
        persistent_workers=use_persistent,
        worker_init_fn=worker_init,
        **loader_kwargs,
    )

    if len(train_loader) == 0 or len(val_loader) == 0:
        raise ValueError(
            f"Empty DataLoader (train batches: {len(train_loader)}, val batches: {len(val_loader)}). "
            f"Check CACHE_DIR/splits or reduce batch_size={batch_size}."
        )

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_epochs, epochs)
    scaler = torch.amp.GradScaler(enabled=use_scaler)

    start_epoch = 1
    best_val_top1 = 0.0
    best_path = os.path.join(checkpoint_dir, "best_sign_model.pth")
    last_path = os.path.join(checkpoint_dir, "last_sign_model.pth")

    # Auto-resume from last_sign_model.pth if resume_path is not explicitly set
    effective_resume = resume_path or (last_path if os.path.isfile(last_path) else None)
    if effective_resume and os.path.isfile(effective_resume):
        print(f"Resuming training from checkpoint: {effective_resume}")
        ckpt = torch.load(effective_resume, map_location=device, weights_only=False)
        raw_model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if "scaler_state_dict" in ckpt and use_scaler:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_val_top1 = ckpt.get("best_val_top1", 0.0)
        print(f"  --> Resumed at Epoch {start_epoch} (Best Val Top-1 so far: {best_val_top1:.2f}%)")

    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(
        f"Device: {device} ({gpu_name}) | AMP: {amp_dtype if device.type == 'cuda' else 'off'} | "
        f"Workers: {hw['num_workers']} | Batch: {batch_size} | "
        f"Train: {len(train_dataset)} | Val: {len(val_dataset)}"
    )

    for epoch in range(start_epoch, epochs + 1):
        start_time = time.time()

        train_loss, train_top1, train_top5 = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, amp_dtype
        )
        val_loss, val_top1, val_top5 = validate(
            model, val_loader, criterion, device, amp_dtype
        )

        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - start_time

        print(
            f"Epoch [{epoch:03d}/{epochs:03d}] ({elapsed:.1f}s) | LR: {current_lr:.2e} | "
            f"Train Loss: {train_loss:.4f} Top-1: {train_top1:.2f}% Top-5: {train_top5:.2f}% | "
            f"Val Loss: {val_loss:.4f} Top-1: {val_top1:.2f}% Top-5: {val_top5:.2f}%"
        )

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": raw_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_val_top1": max(best_val_top1, val_top1),
        }
        torch.save(checkpoint, last_path)

        if val_top1 > best_val_top1:
            best_val_top1 = val_top1
            torch.save(checkpoint, best_path)
            print(f"  --> Saved new best model (Val Top-1: {best_val_top1:.2f}%)")

    print(f"\nTraining complete! Best Validation Top-1 Accuracy: {best_val_top1:.2f}%")
    return best_path


if __name__ == "__main__":
    cfg = SLConfig()
    random.seed(cfg.SEED)
    np.random.seed(cfg.SEED)
    torch.manual_seed(cfg.SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.SEED)

    checkpoint_dir = os.getenv("ASL_CHECKPOINT_DIR", "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    train_df = pd.read_csv(cfg.SPLITS_DIR / "train.csv")
    val_df = pd.read_csv(cfg.SPLITS_DIR / "val.csv")

    train_df = train_df.dropna(subset=[cfg.VIDEO_COL, cfg.LABEL_COL]).reset_index(drop=True)
    train_df[cfg.LABEL_COL] = train_df[cfg.LABEL_COL].astype(str).str.strip()
    unique_labels = sorted(train_df[cfg.LABEL_COL].unique().tolist())
    label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}

    val_df = val_df.dropna(subset=[cfg.VIDEO_COL, cfg.LABEL_COL]).copy()
    val_df[cfg.LABEL_COL] = val_df[cfg.LABEL_COL].astype(str).str.strip()
    val_df = val_df[val_df[cfg.LABEL_COL].isin(label_to_idx)].reset_index(drop=True)

    with open(os.path.join(checkpoint_dir, "label_map.json"), "w", encoding="utf-8") as f:
        json.dump(label_to_idx, f, indent=2)

    train_dataset = FeatureDataset(
        df=train_df,
        label_to_idx=label_to_idx,
        config=cfg,
        is_train=True,
        preload=True,
    )
    val_dataset = FeatureDataset(
        df=val_df,
        label_to_idx=label_to_idx,
        config=cfg,
        is_train=False,
        preload=True,
    )

    model = SLNeuralNetwork(
        in_features=cfg.IN_FEATURES,
        num_classes=len(label_to_idx),
        hidden_dim=cfg.HIDDEN_DIM,
        dropout=0.2,
    )

    # Use larger batch size automatically when a CUDA GPU is available
    batch_size = 128 if torch.cuda.is_available() else cfg.BATCH_SIZE

    fit(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        epochs=cfg.EPOCHS,
        batch_size=batch_size,
        lr=cfg.LR,
        weight_decay=cfg.WEIGHT_DECAY,
        checkpoint_dir=checkpoint_dir,
    )
