"""Final held-out test evaluation: computes every required metric and writes
the full report (PNG plots + multi-sheet Excel workbook)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.config import Config, load_config, setup_logging
from src.dataset.loader import build_datasets
from src.models.lightweight_model import LMFCNet
from src.preprocessing.metadata import class_names_for_mode
from src.training.losses import build_loss_fn
from src.training.metrics import compute_model_size_kb, count_flops, measure_inference_time
from src.training.report import generate_excel_report, generate_plots
from src.training.train import effective_num_workers, get_device
from src.training.validate import evaluate

logger = logging.getLogger(__name__)


def _load_history(history_path: str = "outputs/training_history.json") -> dict:
    """Load per-epoch training history saved by `run_training`, or a stub if absent."""
    path = Path(history_path)
    if path.exists():
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    logger.warning("No training history found at %s; loss-curve plot/sheet will be empty.", path)
    return {
        "epoch": [], "train_loss": [], "val_loss": [], "val_accuracy": [],
        "val_precision": [], "val_recall": [], "val_f1": [], "val_mcc": [],
        "val_mse": [], "val_roc_auc": [],
    }


def run_test(cfg: Config, checkpoint_path: str = "weights/lmfcnet_best.pt") -> dict:
    """Load the best checkpoint, report full test-set metrics, and generate plots + Excel.

    Args:
        cfg: Global configuration.
        checkpoint_path: Path to the saved model checkpoint.

    Returns:
        Dict of all computed metrics (also written to ``outputs/test_report.json``).
    """
    device = get_device(cfg.training.device)
    _, _, test_ds = build_datasets(cfg)
    test_loader = DataLoader(
        test_ds, batch_size=cfg.training.batch_size, shuffle=False,
        num_workers=effective_num_workers(cfg.training.num_workers),
    )

    model = LMFCNet.from_config(cfg.model).to(device)
    ckpt_path = Path(checkpoint_path)
    if ckpt_path.exists():
        checkpoint = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        logger.info("Loaded checkpoint from %s", ckpt_path)
    else:
        logger.warning("Checkpoint %s not found; evaluating randomly initialized model.", ckpt_path)

    loss_fn = build_loss_fn(cfg.training)
    metrics, test_loss = evaluate(model, test_loader, loss_fn, device)

    n_ecg = int(cfg.preprocessing.target_fs_ecg * cfg.window.seconds)
    n_pcg = int(cfg.preprocessing.target_fs_pcg * cfg.window.seconds)
    ecg_dummy = torch.randn(1, 1, n_ecg).to(device)
    pcg_dummy = torch.randn(1, 1, n_pcg).to(device)
    inference_ms = measure_inference_time(model, ecg_dummy, pcg_dummy)
    flops = count_flops(model, tuple(ecg_dummy.shape), tuple(pcg_dummy.shape), device=device)
    n_params = model.count_parameters()
    model_size_kb = compute_model_size_kb(model)

    efficiency = {
        "inference_time_ms": inference_ms,
        "flops": flops,
        "n_parameters": n_params,
        "model_size_kb": model_size_kb,
    }

    report = {
        "test_loss": test_loss,
        "accuracy": metrics.accuracy,
        "precision": metrics.precision,
        "recall": metrics.recall,
        "f1": metrics.f1,
        "mcc": metrics.mcc,
        "mse": metrics.mse,
        "roc_auc": metrics.roc_auc,
        "confusion_matrix": metrics.confusion.tolist(),
        **efficiency,
    }

    out_path = Path("outputs/test_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    logger.info("Test report saved to %s", out_path)
    logger.info("Test metrics: %s", report)

    # --- Full plots + Excel report ---------------------------------------
    class_names = class_names_for_mode(cfg.dataset.label_mode)
    history = _load_history()

    plot_paths = generate_plots(history, metrics, efficiency, class_names, cfg.reporting.plots_dir)
    excel_path = generate_excel_report(history, metrics, efficiency, class_names, cfg.reporting.excel_path)

    logger.info("Report plots: %s", plot_paths)
    logger.info("Excel report: %s", excel_path)

    return report


if __name__ == "__main__":
    setup_logging()
    config = load_config("config.yaml")
    run_test(config)
