"""Main training entry point for LMFCNet on EPHNOGRAM.

Shows a live progress bar with percentage complete for every epoch (batch
progress) and for the run as a whole, and records the full per-epoch
training history so :mod:`src.training.report` can render loss curves,
confusion matrices, F1 curves, MCC, MSE, and efficiency plots/Excel after
training finishes.

Memory-safety notes (Colab GPUs are often only 12-16GB):
- Mixed precision (AMP) is used automatically on CUDA when
  ``cfg.training.use_amp`` is true, roughly halving activation memory.
- Gradient norm clipping guards against loss spikes/NaNs.
- ``torch.cuda.empty_cache()`` is called between epochs so freed but
  cached CUDA memory is returned to the driver, and a CUDA
  out-of-memory error is caught, the cache cleared, and retried once at
  half the batch size rather than crashing the whole run.
"""

from __future__ import annotations

import json
import logging
import platform
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.config import Config, load_config, setup_logging
from src.dataset.loader import build_datasets
from src.dataset.sampler import build_weighted_sampler
from src.models.lightweight_model import LMFCNet
from src.training.losses import build_loss_fn
from src.training.validate import evaluate

logger = logging.getLogger(__name__)


def get_device(device_cfg: str) -> torch.device:
    """Resolve the configured device string ('auto'|'cpu'|'cuda') to a torch.device."""
    if device_cfg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_cfg)


def build_optimizer(model: nn.Module, cfg: Config) -> torch.optim.Optimizer:
    """Build the AdamW optimizer per configuration."""
    if cfg.training.optimizer.lower() != "adamw":
        logger.warning("Only 'adamw' is implemented; falling back to AdamW regardless of config value.")
    return torch.optim.AdamW(model.parameters(), lr=cfg.training.learning_rate, weight_decay=cfg.training.weight_decay)


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: Config) -> torch.optim.lr_scheduler._LRScheduler:
    """Build the cosine-annealing LR scheduler per configuration."""
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.training.epochs)


def effective_num_workers(configured: int) -> int:
    """Clamp DataLoader worker count to 0 on Windows.

    Windows has no ``fork()``; ``multiprocessing`` there uses ``spawn``,
    which re-imports the launching module in each worker process. Inside an
    interactive Jupyter kernel (as opposed to a real ``.py`` script run with
    ``python -m ...``), that launching "module" is the kernel itself, which
    routinely causes DataLoader workers to hang or crash with num_workers>0
    on Windows + Jupyter specifically (this does not affect Colab/Linux/macOS,
    which use ``fork``). Forcing 0 workers there trades a bit of data-loading
    throughput for a training loop that reliably starts.
    """
    if configured > 0 and platform.system() == "Windows":
        logger.warning(
            "num_workers=%d requested, but running on Windows inside a Jupyter "
            "kernel — forcing num_workers=0 to avoid known DataLoader multiprocessing "
            "hangs/crashes on this platform.", configured,
        )
        return 0
    return configured


def _make_loaders(cfg: Config, train_ds, val_ds, batch_size: int) -> tuple[DataLoader, DataLoader]:
    """Build train/val DataLoaders for a given batch size (used for OOM-retry with a smaller batch)."""
    sampler = build_weighted_sampler(train_ds.labels) if len(train_ds) > 0 else None
    pin_memory = bool(cfg.training.pin_memory) and torch.cuda.is_available()
    num_workers = effective_num_workers(cfg.training.num_workers)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, sampler=sampler,
        shuffle=(sampler is None), num_workers=num_workers, drop_last=False,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
    epoch: int,
    total_epochs: int,
    scaler: "torch.cuda.amp.GradScaler | None" = None,
    grad_clip_norm: float = 0.0,
) -> float:
    """Run one full training epoch, showing a live % progress bar, and return the mean loss."""
    model.train()
    running_loss = 0.0
    n_batches = 0
    use_amp = scaler is not None and scaler.is_enabled()

    n_total_batches = len(loader)
    progress = tqdm(
        loader,
        total=n_total_batches,
        desc=f"Epoch {epoch:03d}/{total_epochs:03d}",
        unit="batch",
        leave=False,
    )
    for batch in progress:
        ecg = batch["ecg"].to(device, non_blocking=True)
        pcg = batch["pcg"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(ecg, pcg)
            loss = loss_fn(logits, labels)

        if use_amp:
            scaler.scale(loss).backward()
            if grad_clip_norm and grad_clip_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip_norm and grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()

        running_loss += loss.item()
        n_batches += 1
        pct_done = 100.0 * n_batches / max(1, n_total_batches)
        progress.set_postfix(loss=f"{running_loss / n_batches:.4f}", pct=f"{pct_done:.0f}%")

        # Drop references promptly so CUDA can reclaim activation memory
        # before the next batch is queued.
        del ecg, pcg, labels, logits, loss

    progress.close()
    return running_loss / max(1, n_batches)


def _train_full(cfg: Config, device: torch.device, train_ds, val_ds, batch_size: int) -> tuple[str, dict]:
    """Actual training loop, factored out so it can be retried with a smaller batch size on CUDA OOM."""
    train_loader, val_loader = _make_loaders(cfg, train_ds, val_ds, batch_size)

    model = LMFCNet.from_config(cfg.model).to(device)
    logger.info("Model parameters: %d", model.count_parameters())

    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    loss_fn = build_loss_fn(cfg.training)

    use_amp = bool(cfg.training.use_amp) and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    if use_amp:
        logger.info("Mixed-precision (AMP) training enabled.")

    best_val_f1 = -1.0
    patience_counter = 0
    weights_dir = Path("weights")
    weights_dir.mkdir(parents=True, exist_ok=True)
    best_path = weights_dir / "lmfcnet_best.pt"

    history: dict[str, list] = {
        "epoch": [], "train_loss": [], "val_loss": [], "val_accuracy": [],
        "val_precision": [], "val_recall": [], "val_f1": [], "val_mcc": [],
        "val_mse": [], "val_roc_auc": [],
    }

    epoch_bar = tqdm(range(1, cfg.training.epochs + 1), desc="Overall training progress", unit="epoch")
    for epoch in epoch_bar:
        train_loss = train_one_epoch(
            model, train_loader, optimizer, loss_fn, device, epoch, cfg.training.epochs,
            scaler=scaler, grad_clip_norm=cfg.training.grad_clip_norm,
        )
        val_metrics, val_loss = evaluate(model, val_loader, loss_fn, device, use_amp=use_amp)
        scheduler.step()

        if device.type == "cuda":
            torch.cuda.empty_cache()

        overall_pct = 100.0 * epoch / cfg.training.epochs
        epoch_bar.set_postfix(
            overall_pct=f"{overall_pct:.1f}%", train_loss=f"{train_loss:.4f}",
            val_f1=f"{val_metrics.f1:.4f}", val_mcc=f"{val_metrics.mcc:.4f}",
        )

        logger.info(
            "Epoch %03d/%03d (%.1f%% complete) | train_loss=%.4f | val_loss=%.4f | "
            "val_acc=%.4f | val_f1=%.4f | val_mcc=%.4f | val_mse=%.4f | val_auc=%.4f",
            epoch, cfg.training.epochs, overall_pct, train_loss, val_loss,
            val_metrics.accuracy, val_metrics.f1, val_metrics.mcc, val_metrics.mse, val_metrics.roc_auc,
        )

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_metrics.accuracy)
        history["val_precision"].append(val_metrics.precision)
        history["val_recall"].append(val_metrics.recall)
        history["val_f1"].append(val_metrics.f1)
        history["val_mcc"].append(val_metrics.mcc)
        history["val_mse"].append(val_metrics.mse)
        history["val_roc_auc"].append(val_metrics.roc_auc)

        val_score = val_metrics.f1 if not np.isnan(val_metrics.f1) else -train_loss
        if val_score > best_val_f1:
            best_val_f1 = val_score
            patience_counter = 0
            torch.save({"model_state_dict": model.state_dict(), "config": cfg.model.__dict__}, best_path)
            logger.info("New best model saved (val_f1=%.4f) -> %s", best_val_f1, best_path)
        else:
            patience_counter += 1
            if patience_counter >= cfg.training.early_stopping_patience:
                logger.info("Early stopping triggered at epoch %d (no improvement for %d epochs)", epoch, patience_counter)
                break

    epoch_bar.close()

    history_path = Path("outputs/training_history.json")
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with open(history_path, "w", encoding="utf-8") as fh:
        json.dump(history, fh, indent=2)
    logger.info("Training history saved to %s", history_path)

    del model, optimizer, scheduler, train_loader, val_loader
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return str(best_path), history


def run_training(cfg: Config) -> tuple[str, dict]:
    """Full training run: data -> model -> optimizer -> loop -> checkpointing.

    On CUDA, if training hits an out-of-memory error, the run automatically
    clears the CUDA cache and retries once with half the configured batch
    size (never below 1) instead of crashing.

    Args:
        cfg: Global configuration.

    Returns:
        Tuple ``(best_checkpoint_path, history)`` where ``history`` is a dict
        of per-epoch lists (train_loss, val_loss, val_accuracy, val_precision,
        val_recall, val_f1, val_mcc, val_mse, val_roc_auc) suitable for
        :mod:`src.training.report`.
    """
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    device = get_device(cfg.training.device)
    logger.info("Training on device: %s", device)

    train_ds, val_ds, test_ds = build_datasets(cfg)

    batch_size = cfg.training.batch_size
    try:
        return _train_full(cfg, device, train_ds, val_ds, batch_size)
    except torch.cuda.OutOfMemoryError:
        if device.type != "cuda" or batch_size <= 1:
            raise
        retry_batch_size = max(1, batch_size // 2)
        logger.warning(
            "CUDA out of memory at batch_size=%d. Clearing cache and retrying once with batch_size=%d.",
            batch_size, retry_batch_size,
        )
        torch.cuda.empty_cache()
        return _train_full(cfg, device, train_ds, val_ds, retry_batch_size)


if __name__ == "__main__":
    setup_logging()
    config = load_config("config.yaml")
    run_training(config)
