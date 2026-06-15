"""
Evaluation utilities for the scam call text classifier.

Computes accuracy, precision, recall, F1 score, and generates a
confusion matrix plot.
"""

import logging
from typing import Dict, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving figures
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader
from transformers import Trainer

from src.config import Config
from src.dataset import ScamDataset

logger = logging.getLogger(__name__)


def compute_metrics(
    predictions: np.ndarray,
    labels: np.ndarray,
) -> Dict[str, float]:
    """
    Compute classification metrics from predictions and ground-truth labels.

    Args:
        predictions: Raw logits or probabilities [num_samples, num_classes].
        labels: Ground-truth labels [num_samples].

    Returns:
        Dict with accuracy, precision, recall, and f1.
    """
    # Convert logits to predicted class indices
    if predictions.ndim == 2:
        preds = np.argmax(predictions, axis=1)
    else:
        preds = predictions

    accuracy = accuracy_score(labels, preds)
    precision = precision_score(labels, preds, average="binary", zero_division=0)
    recall = recall_score(labels, preds, average="binary", zero_division=0)
    f1 = f1_score(labels, preds, average="binary", zero_division=0)

    return {
        "accuracy": round(float(accuracy), 6),
        "precision": round(float(precision), 6),
        "recall": round(float(recall), 6),
        "f1": round(float(f1), 6),
    }


def print_classification_report(
    predictions: np.ndarray,
    labels: np.ndarray,
    title: str = "Classification Report",
) -> None:
    """
    Print a full scikit-learn classification report.

    Args:
        predictions: Predicted class indices [num_samples].
        labels: Ground-truth labels [num_samples].
        title: Heading to print above the report.
    """
    if predictions.ndim == 2:
        preds = np.argmax(predictions, axis=1)
    else:
        preds = predictions

    target_names = [Config.ID2LABEL[i] for i in range(Config.NUM_LABELS)]
    report = classification_report(labels, preds, target_names=target_names,
                                   zero_division=0)
    logger.info(f"\n{title}\n{'=' * len(title)}\n{report}")


def plot_confusion_matrix(
    predictions: np.ndarray,
    labels: np.ndarray,
    save_path: str = str(Config.OUTPUTS_DIR / "confusion_matrix.png"),
    title: str = "Confusion Matrix",
) -> None:
    """
    Generate and save a confusion matrix plot.

    Args:
        predictions: Predicted class indices [num_samples].
        labels: Ground-truth labels [num_samples].
        save_path: Path to save the PNG figure.
        title: Plot title.
    """
    if predictions.ndim == 2:
        preds = np.argmax(predictions, axis=1)
    else:
        preds = predictions

    cm = confusion_matrix(labels, preds)
    target_names = [Config.ID2LABEL[i] for i in range(Config.NUM_LABELS)]

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=target_names,
        yticklabels=target_names,
    )
    plt.title(title)
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info(f"Confusion matrix saved to {save_path}")


def evaluate_model(
    trainer: Trainer,
    dataset: ScamDataset,
    dataset_name: str = "Dataset",
) -> Dict[str, float]:
    """
    Evaluate the model on a given dataset and print metrics + confusion matrix.

    Args:
        trainer: Hugging Face Trainer with trained model.
        dataset: ScamDataset to evaluate on.
        dataset_name: Human-readable name (e.g. 'Validation', 'Test').

    Returns:
        Dict of metric values.
    """
    logger.info(f"\nEvaluating on {dataset_name} set...")

    # Get predictions
    predictions_output = trainer.predict(dataset)
    predictions = predictions_output.predictions
    labels = predictions_output.label_ids

    # Compute metrics
    metrics = compute_metrics(predictions, labels)
    logger.info(f"{dataset_name} Metrics:")
    for metric_name, value in metrics.items():
        logger.info(f"  {metric_name}: {value:.4f}")

    # Print detailed classification report
    print_classification_report(predictions, labels,
                                title=f"{dataset_name} Classification Report")

    # Generate confusion matrix
    plot_confusion_matrix(
        predictions, labels,
        save_path=str(Config.OUTPUTS_DIR / f"confusion_matrix_{dataset_name.lower()}.png"),
        title=f"Confusion Matrix — {dataset_name}",
    )

    return metrics


def evaluate_loader(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    dataset_name: str = "Dataset",
) -> Dict[str, float]:
    """
    Evaluate a raw model (non-Trainer) using a DataLoader.

    Used by inference / export scripts that load the model outside the Trainer.

    Args:
        model: The ScamClassifier model.
        dataloader: DataLoader yielding input_ids, attention_mask, labels.
        device: torch device.
        dataset_name: Human-readable name.

    Returns:
        Dict of metric values.
    """
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs["logits"]
            preds = torch.argmax(logits, dim=1)

            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)

    metrics = compute_metrics(all_preds, all_labels)
    logger.info(f"{dataset_name} Metrics:")
    for metric_name, value in metrics.items():
        logger.info(f"  {metric_name}: {value:.4f}")

    print_classification_report(all_preds, all_labels,
                                title=f"{dataset_name} Classification Report")
    plot_confusion_matrix(
        all_preds, all_labels,
        save_path=str(Config.OUTPUTS_DIR / f"confusion_matrix_{dataset_name.lower()}.png"),
        title=f"Confusion Matrix — {dataset_name}",
    )

    return metrics
