"""
Metrics computation for scam detection evaluation.
"""

import json
import logging
from typing import Dict, Tuple

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import path_cfg

logger = logging.getLogger(__name__)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Compute accuracy, precision, recall, and F1 score.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.

    Returns:
        Dictionary with metric names and values.
    """
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="binary", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="binary", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average="binary", zero_division=0)),
    }


def compute_metrics_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> Dict[str, float]:
    """
    Convert logits to predictions and compute metrics.

    Args:
        logits: Model output logits of shape (N, 2).
        labels: Ground truth labels of shape (N,).

    Returns:
        Dictionary of metric values.
    """
    preds = torch.argmax(logits, dim=1).cpu().numpy()
    labels_np = labels.cpu().numpy()
    return compute_metrics(labels_np, preds)


def print_classification_report(y_true: np.ndarray, y_pred: np.ndarray, target_names=None):
    """
    Print a full sklearn classification report.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        target_names: Optional class name list.
    """
    if target_names is None:
        target_names = ["LEGITIMATE", "SCAM"]
    report = classification_report(y_true, y_pred, target_names=target_names, digits=4)
    print("\n" + "=" * 60)
    print("CLASSIFICATION REPORT")
    print("=" * 60)
    print(report)
    print("=" * 60 + "\n")


def save_metrics_json(metrics: Dict[str, float], filepath: str = None):
    """
    Save metrics dictionary to a JSON file.

    Args:
        metrics: Dictionary of metric name → value.
        filepath: Output path (defaults to config path).
    """
    if filepath is None:
        filepath = path_cfg.metrics_json

    with open(filepath, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Saved metrics to {filepath}")


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list = None,
    filepath: str = None,
    normalize: bool = True,
):
    """
    Generate and save a confusion matrix plot.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        class_names: List of class display names.
        filepath: Output path for the PNG.
        normalize: If True, show percentages instead of raw counts.
    """
    if class_names is None:
        class_names = ["LEGITIMATE", "SCAM"]

    if filepath is None:
        filepath = path_cfg.confusion_matrix_png

    cm = confusion_matrix(y_true, y_pred)

    if normalize:
        cm_display = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
        fmt = ".2%"
        title = "Confusion Matrix (Normalized)"
    else:
        cm_display = cm
        fmt = "d"
        title = "Confusion Matrix"

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm_display, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True Label",
        xlabel="Predicted Label",
        title=title,
    )

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Annotate cells
    thresh = cm_display.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i,
                format(cm_display[i, j], fmt) if normalize else format(cm[i, j], fmt),
                ha="center", va="center",
                color="white" if cm_display[i, j] > thresh else "black",
                fontsize=13,
            )

    fig.tight_layout()
    plt.savefig(filepath, dpi=150)
    plt.close()
    logger.info(f"Saved confusion matrix to {filepath}")
