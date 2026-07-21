"""Generate the full evaluation report — plots (PNG) and a workbook (XLSX) —
covering confusion matrix, MCC, F1 curve, accuracy, precision/recall, MSE,
training/validation loss curves, and efficiency (inference time, FLOPs,
parameter count, model size).
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from src.training.metrics import EpochMetrics

logger = logging.getLogger(__name__)

_FONT_NAME = "Arial"
_HEADER_FILL = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
_HEADER_FONT = Font(name=_FONT_NAME, bold=True, color="FFFFFF")
_BODY_FONT = Font(name=_FONT_NAME)


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------

def plot_training_curves(history: dict, out_path: str) -> str:
    """Plot training loss vs. validation loss across epochs."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history["epoch"], history["train_loss"], label="Training loss", color="#1F77B4", linewidth=2)
    ax.plot(history["epoch"], history["val_loss"], label="Validation loss", color="#D62728", linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training vs. Validation Loss")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], out_path: str) -> str:
    """Plot an annotated confusion-matrix heatmap."""
    fig, ax = plt.subplots(figsize=(5.5, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion Matrix")

    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_f1_curve(f1_curve: tuple, out_path: str) -> str:
    """Plot F1 score across decision thresholds, marking the optimal threshold."""
    thresholds, f1_scores = f1_curve
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(thresholds, f1_scores, color="#2CA02C", linewidth=2)
    if len(f1_scores):
        best_idx = int(np.argmax(f1_scores))
        ax.scatter([thresholds[best_idx]], [f1_scores[best_idx]], color="#D62728", zorder=5)
        ax.annotate(
            f"best F1={f1_scores[best_idx]:.3f}\n@thr={thresholds[best_idx]:.2f}",
            (thresholds[best_idx], f1_scores[best_idx]),
            textcoords="offset points", xytext=(10, -15),
        )
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("F1 score")
    ax.set_title("F1 Score vs. Decision Threshold")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_metrics_bar(metrics: EpochMetrics, out_path: str) -> str:
    """Bar chart of accuracy, precision, recall, F1, MCC (MCC on its own -1..1 scale)."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), gridspec_kw={"width_ratios": [3, 1]})

    names = ["Accuracy", "Precision", "Recall", "F1"]
    values = [metrics.accuracy, metrics.precision, metrics.recall, metrics.f1]
    axes[0].bar(names, values, color=["#1F77B4", "#FF7F0E", "#2CA02C", "#D62728"])
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Classification Metrics")
    for i, v in enumerate(values):
        axes[0].text(i, v + 0.02, f"{v:.3f}", ha="center")

    axes[1].bar(["MCC"], [metrics.mcc], color="#9467BD")
    axes[1].set_ylim(-1, 1)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_title("Matthews Corr. Coef.")
    axes[1].text(0, metrics.mcc + (0.05 if metrics.mcc >= 0 else -0.1), f"{metrics.mcc:.3f}", ha="center")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_efficiency(efficiency: dict, out_path: str) -> str:
    """Bar charts summarizing model efficiency: latency, FLOPs, parameters, size."""
    fig, axes = plt.subplots(1, 4, figsize=(14, 4))

    axes[0].bar(["Inference"], [efficiency["inference_time_ms"]], color="#1F77B4")
    axes[0].set_title("Latency (ms)")
    axes[0].text(0, efficiency["inference_time_ms"], f"{efficiency['inference_time_ms']:.2f}", ha="center", va="bottom")

    axes[1].bar(["FLOPs"], [efficiency["flops"] / 1000.0], color="#FF7F0E")
    axes[1].set_title("FLOPs (K)")
    axes[1].text(0, efficiency["flops"] / 1000.0, f"{efficiency['flops'] / 1000.0:.1f}K", ha="center", va="bottom")

    axes[2].bar(["Params"], [efficiency["n_parameters"] / 1000.0], color="#2CA02C")
    axes[2].set_title("Parameters (K)")
    axes[2].text(0, efficiency["n_parameters"] / 1000.0, f"{efficiency['n_parameters'] / 1000.0:.1f}K", ha="center", va="bottom")

    axes[3].bar(["Size"], [efficiency["model_size_kb"]], color="#D62728")
    axes[3].set_title("Model Size (KB)")
    axes[3].text(0, efficiency["model_size_kb"], f"{efficiency['model_size_kb']:.1f} KB", ha="center", va="bottom")

    fig.suptitle("Embedded-Deployment Efficiency")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def generate_plots(history: dict, test_metrics: EpochMetrics, efficiency: dict, class_names: list[str], out_dir: str) -> dict[str, str]:
    """Generate every required plot as a PNG file.

    Args:
        history: Per-epoch training history (see :func:`src.training.train.run_training`).
        test_metrics: :class:`EpochMetrics` computed on the held-out test split.
        efficiency: Dict with 'inference_time_ms', 'flops', 'n_parameters', 'model_size_kb'.
        class_names: Human-readable class names, in label-index order.
        out_dir: Directory to write PNG files into.

    Returns:
        Dict mapping a short name to the written file path.
    """
    out_dir_path = Path(out_dir)
    out_dir_path.mkdir(parents=True, exist_ok=True)

    paths = {}
    paths["training_curves"] = plot_training_curves(history, str(out_dir_path / "training_curves.png"))
    paths["confusion_matrix"] = plot_confusion_matrix(test_metrics.confusion, class_names, str(out_dir_path / "confusion_matrix.png"))
    paths["metrics_bar"] = plot_metrics_bar(test_metrics, str(out_dir_path / "metrics_bar.png"))
    paths["efficiency"] = plot_efficiency(efficiency, str(out_dir_path / "efficiency.png"))
    if test_metrics.f1_curve is not None:
        paths["f1_curve"] = plot_f1_curve(test_metrics.f1_curve, str(out_dir_path / "f1_curve.png"))

    logger.info("Saved %d report plots to %s", len(paths), out_dir_path)
    return paths


# --------------------------------------------------------------------------
# Excel report
# --------------------------------------------------------------------------

def _style_header_row(ws, row: int, n_cols: int) -> None:
    for col in range(1, n_cols + 1):
        cell = ws.cell(row=row, column=col)
        cell.font = _HEADER_FONT
        cell.fill = _HEADER_FILL
        cell.alignment = Alignment(horizontal="center")


def _autosize_columns(ws, n_cols: int, width: int = 16) -> None:
    for col in range(1, n_cols + 1):
        ws.column_dimensions[get_column_letter(col)].width = width


def _write_training_history_sheet(wb: Workbook, history: dict) -> str:
    ws = wb.create_sheet("Training History")
    headers = [
        "Epoch", "Train Loss", "Val Loss", "Val Accuracy", "Val Precision",
        "Val Recall", "Val F1", "Val MCC", "Val MSE", "Val ROC-AUC",
    ]
    ws.append(headers)
    _style_header_row(ws, 1, len(headers))

    keys = [
        "epoch", "train_loss", "val_loss", "val_accuracy", "val_precision",
        "val_recall", "val_f1", "val_mcc", "val_mse", "val_roc_auc",
    ]
    n_epochs = len(history["epoch"])
    for i in range(n_epochs):
        row = [history[k][i] for k in keys]
        ws.append(row)

    for row in range(2, n_epochs + 2):
        for col in range(2, len(headers) + 1):
            ws.cell(row=row, column=col).number_format = "0.0000"
            ws.cell(row=row, column=col).font = _BODY_FONT
        ws.cell(row=row, column=1).font = _BODY_FONT

    _autosize_columns(ws, len(headers))

    # Line chart embedded directly in the sheet (train vs val loss).
    chart = LineChart()
    chart.title = "Training vs Validation Loss"
    chart.x_axis.title = "Epoch"
    chart.y_axis.title = "Loss"
    data = Reference(ws, min_col=2, max_col=3, min_row=1, max_row=n_epochs + 1)
    cats = Reference(ws, min_col=1, min_row=2, max_row=n_epochs + 1)
    chart.add_data(data, titles_from_data=True)
    chart.set_categories(cats)
    ws.add_chart(chart, f"L2")

    return ws.title


def _write_test_metrics_sheet(wb: Workbook, test_metrics: EpochMetrics, class_names: list[str]) -> str:
    ws = wb.create_sheet("Test Metrics")
    ws.append(["Metric", "Value"])
    _style_header_row(ws, 1, 2)

    rows = [
        ("Accuracy", test_metrics.accuracy),
        ("Precision", test_metrics.precision),
        ("Recall", test_metrics.recall),
        ("F1 Score", test_metrics.f1),
        ("MCC", test_metrics.mcc),
        ("MSE", test_metrics.mse),
        ("ROC-AUC", test_metrics.roc_auc),
    ]
    for name, value in rows:
        ws.append([name, value])

    for row in range(2, len(rows) + 2):
        ws.cell(row=row, column=1).font = _BODY_FONT
        ws.cell(row=row, column=2).font = _BODY_FONT
        ws.cell(row=row, column=2).number_format = "0.0000"

    _autosize_columns(ws, 2, width=20)

    # Confusion matrix table below the metrics.
    start_row = len(rows) + 4
    ws.cell(row=start_row, column=1, value="Confusion Matrix").font = Font(name=_FONT_NAME, bold=True)
    cm = test_metrics.confusion
    header_row = start_row + 1
    ws.cell(row=header_row, column=1, value="True \\ Pred").font = _HEADER_FONT
    ws.cell(row=header_row, column=1).fill = _HEADER_FILL
    for j, cname in enumerate(class_names):
        cell = ws.cell(row=header_row, column=j + 2, value=cname)
        cell.font = _HEADER_FONT
        cell.fill = _HEADER_FILL
    for i, cname in enumerate(class_names):
        row_idx = header_row + 1 + i
        cell = ws.cell(row=row_idx, column=1, value=cname)
        cell.font = Font(name=_FONT_NAME, bold=True)
        for j in range(len(class_names)):
            val = int(cm[i, j]) if i < cm.shape[0] and j < cm.shape[1] else 0
            ws.cell(row=row_idx, column=j + 2, value=val).font = _BODY_FONT

    return ws.title


def _write_efficiency_sheet(wb: Workbook, efficiency: dict) -> str:
    ws = wb.create_sheet("Efficiency")
    ws.append(["Metric", "Value", "Unit"])
    _style_header_row(ws, 1, 3)

    rows = [
        ("Inference Latency", efficiency["inference_time_ms"], "ms / window (CPU, batch=1)"),
        ("FLOPs", efficiency["flops"], "multiply-adds / forward pass"),
        ("Parameters", efficiency["n_parameters"], "trainable parameters"),
        ("Model Size", efficiency["model_size_kb"], "KB (float32)"),
    ]
    for name, value, unit in rows:
        ws.append([name, value, unit])

    for row in range(2, len(rows) + 2):
        for col in (1, 2, 3):
            ws.cell(row=row, column=col).font = _BODY_FONT
        ws.cell(row=row, column=2).number_format = "0.0000"

    _autosize_columns(ws, 3, width=28)
    return ws.title


def _write_summary_sheet(wb: Workbook, n_epochs: int) -> str:
    """Summary sheet computed via formulas referencing the other sheets (never hardcoded)."""
    ws = wb.create_sheet("Summary", 0)  # index 0 -> first tab
    ws.append(["Summary Statistic", "Value"])
    _style_header_row(ws, 1, 2)

    hist_last_row = n_epochs + 1  # header is row 1
    rows = [
        ("Best Val F1 (across training)", f"=MAX('Training History'!G2:G{hist_last_row})"),
        ("Epoch of Best Val F1", f"=INDEX('Training History'!A2:A{hist_last_row},MATCH(MAX('Training History'!G2:G{hist_last_row}),'Training History'!G2:G{hist_last_row},0))"),
        ("Lowest Val Loss (across training)", f"=MIN('Training History'!C2:C{hist_last_row})"),
        ("Final Train Loss", f"='Training History'!B{hist_last_row}"),
        ("Final Val Loss", f"='Training History'!C{hist_last_row}"),
        ("Test Accuracy", "='Test Metrics'!B2"),
        ("Test F1 Score", "='Test Metrics'!B5"),
        ("Test MCC", "='Test Metrics'!B6"),
        ("Test MSE", "='Test Metrics'!B7"),
        ("Test ROC-AUC", "='Test Metrics'!B8"),
        ("Inference Latency (ms)", "=Efficiency!B2"),
        ("Model Size (KB)", "=Efficiency!B5"),
    ]
    for name, formula in rows:
        ws.append([name, formula])

    for row in range(2, len(rows) + 2):
        ws.cell(row=row, column=1).font = _BODY_FONT
        ws.cell(row=row, column=2).font = _BODY_FONT
        ws.cell(row=row, column=2).number_format = "0.0000"

    _autosize_columns(ws, 2, width=32)
    return ws.title


def generate_excel_report(
    history: dict, test_metrics: EpochMetrics, efficiency: dict, class_names: list[str], out_path: str
) -> str:
    """Build the full multi-sheet Excel workbook (Summary, Training History, Test Metrics, Efficiency).

    Args:
        history: Per-epoch training history dict.
        test_metrics: :class:`EpochMetrics` computed on the held-out test split.
        efficiency: Dict with inference_time_ms/flops/n_parameters/model_size_kb.
        class_names: Human-readable class names, in label-index order.
        out_path: Destination .xlsx path.

    Returns:
        The out_path.

    Note:
        Summary-sheet cells are Excel **formulas** referencing the raw data
        sheets (never hardcoded numbers), so the workbook stays consistent if
        you paste in a different training run's data. Per the project's xlsx
        skill, call ``scripts/recalc.py`` on the output once (via LibreOffice)
        so Excel/Sheets show computed values immediately on open.
    """
    wb = Workbook()
    wb.remove(wb.active)  # drop the default blank sheet; we add our own in order

    _write_training_history_sheet(wb, history)
    _write_test_metrics_sheet(wb, test_metrics, class_names)
    _write_efficiency_sheet(wb, efficiency)
    _write_summary_sheet(wb, n_epochs=len(history["epoch"]))

    out_path_p = Path(out_path)
    out_path_p.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path_p)
    logger.info("Excel report written to %s (run recalc.py to materialize formula values)", out_path_p)
    return str(out_path_p)
