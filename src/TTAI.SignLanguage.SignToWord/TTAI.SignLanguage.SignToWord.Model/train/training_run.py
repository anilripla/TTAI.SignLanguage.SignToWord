import copy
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
import torch.nn.functional as F
from torch.utils.data import DataLoader

from configuration.config import SLConfig
from feature.feature_dataset import FeatureDataset
from train.model import SLNeuralNetwork


class ModelEMA:
    """Exponential Moving Average of model weights for smoother, higher-accuracy validation."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        msd = model.state_dict()
        for k, ema_v in self.ema.state_dict().items():
            model_v = msd[k].detach()
            if ema_v.dtype.is_floating_point:
                ema_v.mul_(self.decay).add_(model_v, alpha=1.0 - self.decay)
            else:
                ema_v.copy_(model_v)


def seed_worker(worker_id: int) -> None:
    """Seeds Python random and NumPy RNGs uniquely per DataLoader worker."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def configure_hardware(device: torch.device, is_preloaded: bool = True) -> dict:
    is_windows = platform.system() == "Windows"

    if device.type == "cuda":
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


def mirror_feature_tensor(x: torch.Tensor, cfg: SLConfig) -> torch.Tensor:
    """Mirrors already-normalized 687-dim feature sequences along the X axis for TTA."""
    # x: (B, T, 687)
    # 0..441: 49 landmarks * 9 (pos_xyz, vel_xyz, acc_xyz) -> negate all X channels (every 3rd starting at 0)
    # 441..567: 42 local hand joints * 3 (LH 0..63, RH 63..126) -> negate X & swap LH <-> RH
    # 567..687: 40 finger bones * 3 (LH 0..60, RH 60..120) -> negate X & swap LH <-> RH
    x_mir = x.clone()

    # 1. Negate all X coordinates across the entire 687-dim vector (since every block is [x, y, z] triplets)
    x_mir[..., 0::3] = -x_mir[..., 0::3]

    # 2. Swap left/right upper-body landmarks in global pos/vel/acc (indices 1<->2, 3<->4, 5<->6)
    g = x_mir[..., :441].view(x.size(0), x.size(1), cfg.NUM_LANDMARKS, 9)
    g[:, :, [1, 2, 3, 4, 5, 6], :] = g[:, :, [2, 1, 4, 3, 6, 5], :]
    x_mir[..., :441] = g.reshape(x.size(0), x.size(1), 441)

    # 3. Swap Left Hand <-> Right Hand in local hand joints (441:504 <-> 504:567)
    lh_local = x_mir[..., 441:504].clone()
    x_mir[..., 441:504] = x_mir[..., 504:567]
    x_mir[..., 504:567] = lh_local

    # 4. Swap Left Hand <-> Right Hand in finger bone vectors (567:627 <-> 627:687)
    lh_bones = x_mir[..., 567:627].clone()
    x_mir[..., 567:627] = x_mir[..., 627:687]
    x_mir[..., 627:687] = lh_bones

    return x_mir


def apply_sequence_mixup(
    x: torch.Tensor,
    y: torch.Tensor,
    num_classes: int,
    alpha: float = 0.2,
    prob: float = 0.5,
    label_smoothing: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Applies temporal-mask-safe Mixup and returns mixed inputs + soft target distributions."""
    B = x.size(0)
    off_value = label_smoothing / max(1, num_classes - 1)
    targets = torch.full((B, num_classes), off_value, device=x.device, dtype=torch.float32)
    targets.scatter_(1, y.unsqueeze(1), 1.0 - label_smoothing)

    if alpha <= 0.0 or random.random() >= prob or B < 2:
        return x, targets

    lam = float(np.random.beta(alpha, alpha))
    perm = torch.randperm(B, device=x.device)
    x_mixed = lam * x + (1.0 - lam) * x[perm]
    targets_mixed = lam * targets + (1.0 - lam) * targets[perm]
    return x_mixed, targets_mixed


def soft_cross_entropy(logits: torch.Tensor, soft_targets: torch.Tensor) -> torch.Tensor:
    log_probs = F.log_softmax(logits, dim=-1)
    return -(soft_targets * log_probs).sum(dim=-1).mean()


def train_one_epoch(
    model: nn.Module,
    raw_model: nn.Module,
    ema: ModelEMA,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    num_classes: int,
    amp_dtype: torch.dtype = torch.float16,
    mixup_alpha: float = 0.2,
    mixup_prob: float = 0.5,
    label_smoothing: float = 0.1,
):
    model.train()
    total_loss = 0.0
    top1_correct = 0.0
    top5_correct = 0.0
    total_samples = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        x_in, soft_y = apply_sequence_mixup(
            x,
            y,
            num_classes=num_classes,
            alpha=mixup_alpha,
            prob=mixup_prob,
            label_smoothing=label_smoothing,
        )

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits = model(x_in)
            loss = soft_cross_entropy(logits, soft_y)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        ema.update(raw_model)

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
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    cfg: SLConfig,
    amp_dtype: torch.dtype = torch.float16,
    use_mirror_tta: bool = True,
):
    model.eval()
    total_loss = 0.0
    top1_correct = 0.0
    top5_correct = 0.0
    total_samples = 0

    can_mirror_tta = use_mirror_tta and (cfg.IN_FEATURES == 687)

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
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

    return (
        total_loss / total_samples,
        (top1_correct / total_samples) * 100.0,
        (top5_correct / total_samples) * 100.0,
    )


def fit(
    model: nn.Module,
    train_dataset,
    val_dataset,
    cfg: SLConfig,
    epochs: int = 80,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    warmup_epochs: int = 5,
    ema_decay: float = 0.999,
    use_mirror_tta: bool = True,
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
    ema = ModelEMA(raw_model, decay=ema_decay)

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

    num_classes = getattr(raw_model, "num_classes", len(train_dataset.samples))
    val_criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_epochs, epochs)
    scaler = torch.amp.GradScaler(enabled=use_scaler)

    start_epoch = 1
    best_val_top1 = 0.0
    best_path = os.path.join(checkpoint_dir, "best_sign_model.pth")
    last_path = os.path.join(checkpoint_dir, "last_sign_model.pth")

    effective_resume = resume_path or (last_path if os.path.isfile(last_path) else None)
    if effective_resume and os.path.isfile(effective_resume):
        print(f"Resuming training from checkpoint: {effective_resume}")
        ckpt = torch.load(effective_resume, map_location=device, weights_only=False)

        ckpt_in = ckpt.get("in_features")
        ckpt_hid = ckpt.get("hidden_dim")
        if (ckpt_in and ckpt_in != cfg.IN_FEATURES) or (ckpt_hid and ckpt_hid != cfg.HIDDEN_DIM):
            raise RuntimeError(
                f"Checkpoint architecture mismatch! Checkpoint has (in_features={ckpt_in}, hidden_dim={ckpt_hid}), "
                f"but SLConfig specifies (in_features={cfg.IN_FEATURES}, hidden_dim={cfg.HIDDEN_DIM}). "
                f"Use a fresh ASL_CHECKPOINT_DIR for the upgraded architecture."
            )

        raw_model.load_state_dict(ckpt["model_state_dict"])
        if "ema_state_dict" in ckpt:
            ema.ema.load_state_dict(ckpt["ema_state_dict"])
        else:
            ema.ema.load_state_dict(ckpt["model_state_dict"])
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
        f"IN: {cfg.IN_FEATURES} | HIDDEN: {cfg.HIDDEN_DIM} | EMA: {ema_decay} | "
        f"Mirror TTA: {use_mirror_tta} | Train: {len(train_dataset)} | Val: {len(val_dataset)}"
    )

    for epoch in range(start_epoch, epochs + 1):
        start_time = time.time()

        train_loss, train_top1, train_top5 = train_one_epoch(
            model=model,
            raw_model=raw_model,
            ema=ema,
            loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            num_classes=num_classes,
            amp_dtype=amp_dtype,
        )

        # Evaluate using smoothed EMA weights + Mirror TTA
        val_loss, val_top1, val_top5 = validate(
            model=ema.ema,
            loader=val_loader,
            criterion=val_criterion,
            device=device,
            cfg=cfg,
            amp_dtype=amp_dtype,
            use_mirror_tta=use_mirror_tta,
        )

        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - start_time

        print(
            f"Epoch [{epoch:03d}/{epochs:03d}] ({elapsed:.1f}s) | LR: {current_lr:.2e} | "
            f"Train Loss: {train_loss:.4f} Top-1: {train_top1:.2f}% Top-5: {train_top5:.2f}% | "
            f"EMA Val Loss: {val_loss:.4f} Top-1: {val_top1:.2f}% Top-5: {val_top5:.2f}%"
        )

        checkpoint = {
            "epoch": epoch,
            "in_features": cfg.IN_FEATURES,
            "hidden_dim": cfg.HIDDEN_DIM,
            "num_classes": num_classes,
            "model_state_dict": raw_model.state_dict(),
            "ema_state_dict": ema.ema.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_val_top1": max(best_val_top1, val_top1),
        }
        torch.save(checkpoint, last_path)

        if val_top1 > best_val_top1:
            best_val_top1 = val_top1
            # Save EMA weights as the primary model_state_dict in best_sign_model.pth for direct inference
            best_checkpoint = dict(checkpoint)
            best_checkpoint["model_state_dict"] = ema.ema.state_dict()
            torch.save(best_checkpoint, best_path)
            print(f"  --> Saved new best EMA model (Val Top-1: {best_val_top1:.2f}%)")

    print(f"\nTraining complete! Best EMA Validation Top-1 Accuracy: {best_val_top1:.2f}%")
    return best_path


if __name__ == "__main__":
    cfg = SLConfig()
    random.seed(cfg.SEED)
    np.random.seed(cfg.SEED)
    torch.manual_seed(cfg.SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.SEED)

    checkpoint_dir = os.getenv("ASL_CHECKPOINT_DIR", "checkpoints_v2")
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

    batch_size = 128 if torch.cuda.is_available() else cfg.BATCH_SIZE

    fit(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        cfg=cfg,
        epochs=cfg.EPOCHS,
        batch_size=batch_size,
        lr=cfg.LR,
        weight_decay=cfg.WEIGHT_DECAY,
        checkpoint_dir=checkpoint_dir,
    )

