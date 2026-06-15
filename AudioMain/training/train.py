"""
Main training script for the Audio Scam Detection system.

Handles:
    - Dataset loading, splitting, and PyTorch Dataset creation
    - Model initialization
    - Training loop with mixed precision
    - LR scheduling (ReduceLROnPlateau)
    - Early stopping (monitoring validation F1)
    - Checkpoint save/restore
    - Evaluation on validation and test sets
    - Metrics export and confusion matrix generation
"""

import os
import sys
import json
import logging
import random
from typing import Tuple, Optional, Dict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.amp import autocast, GradScaler
from sklearn.model_selection import StratifiedShuffleSplit
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import audio_cfg, model_cfg, path_cfg
from data.dataset import scan_dataset, generate_dataset_report, AudioSample
from data.preprocessing import load_and_preprocess, pad_or_truncate
from data.features import extract_and_cache, extract_mfcc_features
from models.audio_encoder import AudioEncoder
from models.audio_classifier import AudioClassifier
from training.utils import detect_device, get_precision_dtype, print_device_info
from training.metrics import (
    compute_metrics,
    compute_metrics_from_logits,
    print_classification_report,
    save_metrics_json,
    plot_confusion_matrix,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# PyTorch Dataset
# ---------------------------------------------------------------------------

class AudioScamDataset(Dataset):
    """
    PyTorch Dataset that loads WAV files, extracts MFCC features on-the-fly,
    and returns (features, label) pairs.

    Since MFCC time-dimensions vary per file, we use a collate function that
    pads along the time axis.
    """

    def __init__(self, samples: list, label_map: dict = None):
        """
        Args:
            samples: List of tuples (filepath, label).
            label_map: Optional mapping for labels (not needed for 0/1).
        """
        self.samples = samples  # list of (filepath, label)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        filepath, label = self.samples[idx]
        try:
            features = extract_and_cache(filepath)  # (3, 40, T) with caching
        except Exception as e:
            logger.error(f"Error processing {filepath}: {e}")
            # Return a zero tensor as fallback (should not happen with good data)
            features = torch.zeros((3, audio_cfg.n_mfcc, 100), dtype=torch.float32)

        return features, label


def collate_variable_length(batch: list) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Collate function that pads MFCC features along the time axis to the
    maximum length in the batch.

    Args:
        batch: List of (features, label) tuples.
            features shape: (3, 40, T_i) — variable T_i per sample.

    Returns:
        features: Padded tensor of shape (batch, 3, 40, max_T).
        labels: LongTensor of shape (batch,).
    """
    features_list, labels_list = zip(*batch)

    # Find max time dimension
    max_t = max(f.shape[-1] for f in features_list)

    padded_features = []
    for feat in features_list:
        t = feat.shape[-1]
        if t < max_t:
            pad = torch.zeros((feat.shape[0], feat.shape[1], max_t - t), dtype=feat.dtype)
            feat = torch.cat([feat, pad], dim=-1)
        padded_features.append(feat)

    features_batch = torch.stack(padded_features, dim=0)  # (B, 3, 40, max_T)
    labels_batch = torch.tensor(labels_list, dtype=torch.long)

    return features_batch, labels_batch


# ---------------------------------------------------------------------------
# Dataset Splitting
# ---------------------------------------------------------------------------

def split_dataset(
    samples: list,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    seed: int = 42,
) -> Tuple[list, list, list]:
    """
    Perform stratified split into train/val/test sets.

    Args:
        samples: List of AudioSample objects.
        train_ratio: Proportion for training.
        val_ratio: Proportion for validation.
        seed: Random seed for reproducibility.

    Returns:
        Three lists of (filepath, label) tuples: train, val, test.
    """
    filepaths = [s.filepath for s in samples]
    labels = [s.label for s in samples]

    # First split: train vs (val+test)
    test_ratio = 1.0 - train_ratio - val_ratio
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio + test_ratio, random_state=seed)
    train_idx, temp_idx = next(sss1.split(filepaths, labels))

    # Second split: val vs test from temp
    val_relative = val_ratio / (val_ratio + test_ratio)
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=1.0 - val_relative, random_state=seed)
    temp_labels = [labels[i] for i in temp_idx]
    val_idx_rel, test_idx_rel = next(sss2.split(temp_idx, temp_labels))

    val_idx = [temp_idx[i] for i in val_idx_rel]
    test_idx = [temp_idx[i] for i in test_idx_rel]

    train_data = [(filepaths[i], labels[i]) for i in train_idx]
    val_data = [(filepaths[i], labels[i]) for i in val_idx]
    test_data = [(filepaths[i], labels[i]) for i in test_idx]

    logger.info(f"Split: train={len(train_data)}, val={len(val_data)}, test={len(test_data)}")
    return train_data, val_data, test_data


def save_split_csv(data: list, filepath: str):
    """Save a data split as CSV with columns filepath,label."""
    df = pd.DataFrame(data, columns=["filepath", "label"])
    df.to_csv(filepath, index=False)
    logger.info(f"Saved {len(df)} rows to {filepath}")


# ---------------------------------------------------------------------------
# Early Stopping
# ---------------------------------------------------------------------------

class EarlyStopping:
    """Early stopping that monitors a metric and restores the best model."""

    def __init__(self, patience: int = 5, mode: str = "max", verbose: bool = True):
        """
        Args:
            patience: Number of epochs to wait without improvement.
            mode: 'max' for metrics like F1, 'min' for loss.
            verbose: Whether to print messages.
        """
        self.patience = patience
        self.mode = mode
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_state_dict = None

        if mode == "max":
            self.best_score = -float("inf")
        else:
            self.best_score = float("inf")

    def __call__(self, current_score: float, model: nn.Module) -> bool:
        """
        Check if early stopping should trigger.

        Args:
            current_score: Current metric value.
            model: The model to snapshot if improved.

        Returns:
            True if this is a new best, False otherwise.
        """
        improved = False
        if self.mode == "max":
            improved = current_score > self.best_score
        else:
            improved = current_score < self.best_score

        if improved:
            self.best_score = current_score
            self.counter = 0
            self.best_state_dict = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            if self.verbose:
                logger.info(f"  ✓ New best score: {current_score:.4f}")
        else:
            self.counter += 1
            if self.verbose:
                logger.info(f"  No improvement. Patience: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True

        return improved

    def restore_best(self, model: nn.Module):
        """Restore the best model weights."""
        if self.best_state_dict is not None:
            model.load_state_dict(self.best_state_dict)
            logger.info("Restored best model weights.")


# ---------------------------------------------------------------------------
# Training & Evaluation
# ---------------------------------------------------------------------------

def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    scaler: GradScaler,
    amp_dtype: torch.dtype,
    epoch: int,
    use_amp: bool = False,
) -> Dict[str, float]:
    """
    Train the model for one epoch.

    Returns:
        Dictionary with average loss and metrics for the epoch.
    """
    model.train()
    total_loss = 0.0
    all_preds = []
    all_labels = []

    pbar = tqdm(dataloader, desc=f"Train Epoch {epoch}", leave=False)
    for features, labels in pbar:
        features = features.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()

        if use_amp:
            with autocast(device_type=device.type, dtype=amp_dtype):
                logits = model(features)
                loss = criterion(logits, labels)
        else:
            logits = model(features)
            loss = criterion(logits, labels)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * features.size(0)
        preds = torch.argmax(logits, dim=1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    avg_loss = total_loss / len(dataloader.dataset)
    metrics = compute_metrics(np.array(all_labels), np.array(all_preds))

    logger.info(
        f"Train Epoch {epoch:2d} | Loss: {avg_loss:.4f} | "
        f"Acc: {metrics['accuracy']:.4f} | F1: {metrics['f1']:.4f}"
    )
    return {"loss": avg_loss, **metrics}


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    amp_dtype: torch.dtype,
    desc: str = "Eval",
    use_amp: bool = False,
) -> Dict[str, float]:
    """
    Evaluate the model on a validation or test set.

    Returns:
        Dictionary with average loss and metrics.
    """
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []

    pbar = tqdm(dataloader, desc=desc, leave=False)
    for features, labels in pbar:
        features = features.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if use_amp:
            with autocast(device_type=device.type, dtype=amp_dtype):
                logits = model(features)
                loss = criterion(logits, labels)
        else:
            logits = model(features)
            loss = criterion(logits, labels)

        total_loss += loss.item() * features.size(0)
        preds = torch.argmax(logits, dim=1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    avg_loss = total_loss / len(dataloader.dataset)
    metrics = compute_metrics(np.array(all_labels), np.array(all_preds))

    logger.info(
        f"{desc} | Loss: {avg_loss:.4f} | "
        f"Acc: {metrics['accuracy']:.4f} | F1: {metrics['f1']:.4f}"
    )
    return {"loss": avg_loss, **metrics, "preds": all_preds, "labels": all_labels}


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------

def save_checkpoint(
    model: nn.Module,
    optimizer: optim.Optimizer,
    epoch: int,
    best_metric: float,
    save_dir: str,
):
    """
    Save model checkpoint including encoder, classifier, optimizer state, and config.

    Args:
        model: The AudioClassifier model.
        optimizer: The optimizer.
        epoch: Current epoch number.
        best_metric: Best validation metric value.
        save_dir: Directory to save checkpoints.
    """
    os.makedirs(save_dir, exist_ok=True)

    checkpoint = {
        "epoch": epoch,
        "best_metric": best_metric,
        "encoder_state_dict": model.encoder.state_dict(),
        "classifier_state_dict": model.classifier.state_dict(),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": {
            "embedding_dim": model_cfg.audio_embedding_dim,
            "num_classes": model_cfg.num_classes,
            "n_mfcc": audio_cfg.n_mfcc,
            "n_fft": audio_cfg.n_fft,
            "hop_length": audio_cfg.hop_length,
            "target_sr": audio_cfg.target_sr,
        },
    }

    path = os.path.join(save_dir, "best_model.pt")
    torch.save(checkpoint, path)
    logger.info(f"Checkpoint saved to {path}")


def load_checkpoint(save_dir: str, device: torch.device) -> Tuple[nn.Module, dict]:
    """
    Load a saved checkpoint.

    Args:
        save_dir: Directory containing best_model.pt.
        device: Device to load the model onto.

    Returns:
        Tuple of (model, checkpoint_info).
    """
    path = os.path.join(save_dir, "best_model.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = AudioClassifier(
        embedding_dim=checkpoint["config"]["embedding_dim"],
        num_classes=checkpoint["config"]["num_classes"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    logger.info(f"Loaded checkpoint from epoch {checkpoint['epoch']} "
                f"(best metric: {checkpoint['best_metric']:.4f})")
    return model, checkpoint


# ---------------------------------------------------------------------------
# Main Training Pipeline
# ---------------------------------------------------------------------------

def run_training():
    """
    Execute the full training pipeline:
        1. Scan dataset & analyze
        2. Split into train/val/test
        3. Create DataLoaders
        4. Initialize model, optimizer, scheduler
        5. Train with early stopping
        6. Evaluate on test set
        7. Save metrics and plots
    """
    # --- Setup ---
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    os.makedirs(path_cfg.outputs_dir, exist_ok=True)
    os.makedirs(path_cfg.checkpoints_dir, exist_ok=True)

    # --- Reproducibility ---
    random.seed(model_cfg.seed)
    np.random.seed(model_cfg.seed)
    torch.manual_seed(model_cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(model_cfg.seed)

    # --- Device & Precision ---
    print_device_info()
    device = detect_device()
    amp_dtype = get_precision_dtype(device)
    use_amp = device.type == "cuda" and model_cfg.use_amp
    scaler = GradScaler(device.type, enabled=use_amp) if device.type == "cuda" else None

    # --- Dataset Scan & Analysis ---
    print("\n" + "=" * 60)
    print("SCANNING DATASET")
    print("=" * 60)

    if not os.path.isdir(path_cfg.dataset_root):
        logger.error(f"Dataset root not found: {path_cfg.dataset_root}")
        sys.exit(1)

    samples = scan_dataset(path_cfg.dataset_root)
    if len(samples) == 0:
        logger.error("No WAV files found in dataset root!")
        sys.exit(1)

    generate_dataset_report(samples)

    # --- Split ---
    train_data, val_data, test_data = split_dataset(
        samples,
        train_ratio=model_cfg.train_split,
        val_ratio=model_cfg.val_split,
        seed=model_cfg.seed,
    )
    save_split_csv(train_data, path_cfg.train_csv)
    save_split_csv(val_data, path_cfg.val_csv)
    save_split_csv(test_data, path_cfg.test_csv)

    # --- DataLoaders ---
    train_dataset = AudioScamDataset(train_data)
    val_dataset = AudioScamDataset(val_data)
    test_dataset = AudioScamDataset(test_data)

    train_loader = DataLoader(
        train_dataset,
        batch_size=model_cfg.batch_size,
        shuffle=True,
        collate_fn=collate_variable_length,
        num_workers=model_cfg.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=model_cfg.batch_size,
        shuffle=False,
        collate_fn=collate_variable_length,
        num_workers=model_cfg.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=model_cfg.batch_size,
        shuffle=False,
        collate_fn=collate_variable_length,
        num_workers=model_cfg.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    # --- Model ---
    model = AudioClassifier(
        embedding_dim=model_cfg.audio_embedding_dim,
        num_classes=model_cfg.num_classes,
        dropout=model_cfg.classifier_dropout,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model parameters: {total_params:,} total, {trainable_params:,} trainable")

    # --- Optimizer & Loss ---
    optimizer = optim.AdamW(
        model.parameters(),
        lr=model_cfg.learning_rate,
        weight_decay=model_cfg.weight_decay,
    )
    criterion = nn.CrossEntropyLoss()

    # --- LR Scheduler ---
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=model_cfg.lr_factor,
        patience=model_cfg.lr_patience,
        verbose=True,
    )

    # --- Early Stopping ---
    early_stopper = EarlyStopping(
        patience=model_cfg.early_stop_patience,
        mode="max",
        verbose=True,
    )

    # --- Pre-cache Features ---
    print("\n" + "=" * 60)
    print("PRE-CACHING FEATURES")
    print("=" * 60)
    from tqdm import tqdm as tqdm_precache
    all_samples = train_data + val_data + test_data
    logger.info(f"Pre-caching {len(all_samples)} audio feature files...")
    for fp, lbl in tqdm_precache(all_samples, desc="Caching"):
        try:
            extract_and_cache(fp)
        except Exception as e:
            logger.warning(f"Cache error for {fp}: {e}")
    logger.info("Pre-caching complete.")

    # --- Training Loop ---
    print("\n" + "=" * 60)
    print("TRAINING")
    print("=" * 60)

    best_val_f1 = -float("inf")
    train_history = []

    for epoch in range(1, model_cfg.epochs + 1):
        print(f"\n--- Epoch {epoch}/{model_cfg.epochs} ---")

        # Train
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, criterion,
            device, scaler, amp_dtype, epoch,
            use_amp=use_amp,
        )

        # Validate
        val_metrics = evaluate(
            model, val_loader, criterion, device, amp_dtype,
            desc=f"Val Epoch {epoch}",
            use_amp=use_amp,
        )
        val_f1 = val_metrics["f1"]
        val_preds = val_metrics.pop("preds")
        val_labels = val_metrics.pop("labels")

        # Scheduler step
        scheduler.step(val_f1)

        # Early stopping
        improved = early_stopper(val_f1, model)

        # Track best
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            save_checkpoint(model, optimizer, epoch, best_val_f1, path_cfg.best_model_dir)

        train_history.append({
            "epoch": epoch,
            "train": train_metrics,
            "val": {k: v for k, v in val_metrics.items()},
        })

        if early_stopper.early_stop:
            logger.info(f"Early stopping triggered at epoch {epoch}")
            break

    # Restore best model
    early_stopper.restore_best(model)

    # --- Test Evaluation ---
    print("\n" + "=" * 60)
    print("TEST EVALUATION")
    print("=" * 60)

    test_metrics = evaluate(
        model, test_loader, criterion, device, amp_dtype,
        desc="Test",
        use_amp=use_amp,
    )
    test_preds = test_metrics.pop("preds")
    test_labels = test_metrics.pop("labels")

    # Classification report
    print_classification_report(
        np.array(test_labels),
        np.array(test_preds),
        target_names=["LEGITIMATE", "SCAM"],
    )

    # Save metrics
    final_metrics = {
        "test_accuracy": float(test_metrics["accuracy"]),
        "test_precision": float(test_metrics["precision"]),
        "test_recall": float(test_metrics["recall"]),
        "test_f1": float(test_metrics["f1"]),
        "best_val_f1": float(best_val_f1),
        "epochs_trained": len(train_history),
    }
    save_metrics_json(final_metrics)

    # Confusion matrix
    plot_confusion_matrix(
        np.array(test_labels),
        np.array(test_preds),
        class_names=["LEGITIMATE", "SCAM"],
    )

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"  Best Val F1:  {best_val_f1:.4f}")
    print(f"  Test Accuracy: {final_metrics['test_accuracy']:.4f}")
    print(f"  Test F1:       {final_metrics['test_f1']:.4f}")
    print(f"  Model saved:   {path_cfg.best_model_dir}")
    print("=" * 60 + "\n")

    return model, final_metrics


if __name__ == "__main__":
    run_training()
