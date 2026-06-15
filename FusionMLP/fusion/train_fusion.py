"""
FusionMLP Training Script — train the FusionMLP on pre-computed .npz files.

Only trains the FusionMLP classifier. MiniLM and AudioEncoder are NOT loaded
at training time — their embeddings were pre-computed by build_fusion_dataset.py.

Usage:
    python fusion/train_fusion.py
"""

import os
import sys
import json
import time
from pathlib import Path

def _log(msg): print(msg, flush=True)
def _warn(msg): print(f"[WARN] {msg}", flush=True)

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torch.amp import autocast, GradScaler
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "D:/ScamDetectProj/FusionMLP")
from fusion.config import cfg
from fusion.fusion_model import FusionMLP
from fusion.visualize import generate_all_visualizations


# ═══════════════════════════════════════════════════════════════════════════
# Metrics
# ═══════════════════════════════════════════════════════════════════════════

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute accuracy, precision, recall, f1 from numpy arrays."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, save_path: str):
    """Plot and save a confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues", interpolation="nearest")

    classes = ["LEGITIMATE", "SCAM"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(classes)
    ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("FusionMLP Confusion Matrix")

    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                fontsize=16, fontweight="bold",
                color="white" if cm[i, j] > cm.max() / 2 else "black",
            )

    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    _log(f"  Confusion matrix saved to {save_path}")


# ═══════════════════════════════════════════════════════════════════════════
# Early Stopping
# ═══════════════════════════════════════════════════════════════════════════

class EarlyStopping:
    """Early stopping with best model restoration."""

    def __init__(self, patience: int = 5, mode: str = "max", verbose: bool = True):
        self.patience = patience
        self.mode = mode
        self.verbose = verbose
        self.counter = 0
        self.best_score = -float("inf") if mode == "max" else float("inf")
        self.early_stop = False
        self.best_state_dict = None

    def __call__(self, current_score: float, model: nn.Module) -> bool:
        improved = (
            current_score > self.best_score if self.mode == "max"
            else current_score < self.best_score
        )
        if improved:
            self.best_score = current_score
            self.counter = 0
            self.best_state_dict = {
                k: v.cpu().clone() for k, v in model.state_dict().items()
            }
            if self.verbose:
                _log(f"  ✓ New best F1: {current_score:.4f}")
        else:
            self.counter += 1
            if self.verbose:
                _log(
                    f"  No improvement. Patience: {self.counter}/{self.patience}"
                )
            if self.counter >= self.patience:
                self.early_stop = True
        return improved

    def restore_best(self, model: nn.Module):
        if self.best_state_dict is not None:
            model.load_state_dict(self.best_state_dict)
            _log("Restored best model weights.")


# ═══════════════════════════════════════════════════════════════════════════
# Training & Evaluation
# ═══════════════════════════════════════════════════════════════════════════

def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    scaler: GradScaler,
    use_amp: bool,
    epoch: int,
) -> dict:
    """Train one epoch, return loss + metrics."""
    model.train()
    total_loss = 0.0
    all_preds, all_labels = [], []

    pbar = tqdm(dataloader, desc=f"Train Epoch {epoch:2d}", leave=False)
    for X_batch, y_batch in pbar:
        X_batch = X_batch.to(device, non_blocking=True)
        y_batch = y_batch.to(device, non_blocking=True)

        optimizer.zero_grad()

        if use_amp:
            with autocast(device_type=device.type):
                logits = model(X_batch)
                loss = criterion(logits, y_batch)
        else:
            logits = model(X_batch)
            loss = criterion(logits, y_batch)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * X_batch.size(0)
        preds = torch.argmax(logits, dim=1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(y_batch.cpu().tolist())

        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    avg_loss = total_loss / len(dataloader.dataset)
    metrics = compute_metrics(np.array(all_labels), np.array(all_preds))
    _log(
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
    use_amp: bool,
    desc: str = "Eval",
) -> dict:
    """Evaluate model, return loss + metrics + raw preds/labels."""
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []

    for X_batch, y_batch in tqdm(dataloader, desc=desc, leave=False):
        X_batch = X_batch.to(device, non_blocking=True)
        y_batch = y_batch.to(device, non_blocking=True)

        if use_amp:
            with autocast(device_type=device.type):
                logits = model(X_batch)
                loss = criterion(logits, y_batch)
        else:
            logits = model(X_batch)
            loss = criterion(logits, y_batch)

        total_loss += loss.item() * X_batch.size(0)
        preds = torch.argmax(logits, dim=1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(y_batch.cpu().tolist())

    avg_loss = total_loss / len(dataloader.dataset)
    metrics = compute_metrics(np.array(all_labels), np.array(all_preds))
    _log(
        f"{desc:5s} | Loss: {avg_loss:.4f} | "
        f"Acc: {metrics['accuracy']:.4f} | F1: {metrics['f1']:.4f}"
    )
    return {
        "loss": avg_loss,
        **metrics,
        "preds": all_preds,
        "labels": all_labels,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Main Training Pipeline
# ═══════════════════════════════════════════════════════════════════════════

def run_training():
    """
    Full training pipeline:
        1. Load pre-computed .npz files
        2. Sanity checks
        3. Train FusionMLP with early stopping
        4. Evaluate on test set
        5. Save metrics, confusion matrix, visualizations
    """
    cfg.ensure_dirs()
    _set_drive_env()

    # ── Device ──────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _log(f"Device: {device}")
    if device.type == "cuda":
        _log(f"  GPU: {torch.cuda.get_device_name(0)}")
        use_amp = cfg.USE_AMP and torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if use_amp else torch.float32
        _log(f"  AMP: {'BF16' if use_amp else 'FP32'}")
    else:
        use_amp = False
        amp_dtype = torch.float32
        _log("  AMP: disabled (CPU)")

    scaler = GradScaler(device.type, enabled=use_amp) if device.type == "cuda" else None

    # ── Load .npz files ────────────────────────────────────────────────
    _log("\n" + "=" * 60)
    _log("LOADING PRE-COMPUTED DATASETS")
    _log("=" * 60)

    splits = {}
    for split_name in ["train", "val", "test"]:
        npz_path = cfg.OUTPUTS_DIR / f"{split_name}_fusion.npz"
        if not npz_path.exists():
            _log(
                f"{npz_path} not found! Run build_fusion_dataset.py first."
            )
            sys.exit(1)
        data = np.load(npz_path)
        splits[split_name] = {"X": data["X"], "y": data["y"]}
        _log(
            f"  {split_name}: X={data['X'].shape}, y={data['y'].shape} "
            f"(L={np.sum(data['y']==0)}, S={np.sum(data['y']==1)})"
        )

    # ── Sanity Checks ──────────────────────────────────────────────────
    _log("\n" + "-" * 40)
    _log("SANITY CHECKS")
    _log("-" * 40)

    X_train = splits["train"]["X"]
    y_train = splits["train"]["y"]
    _log(f"  Fusion embedding shape: {X_train.shape[1]}  (expected: 512)")
    _log(f"  Train set size:         {len(X_train)}")
    _log(f"  Val set size:           {len(splits['val']['X'])}")
    _log(f"  Test set size:          {len(splits['test']['X'])}")
    _log(f"  Class balance (train):  LEGIT={np.sum(y_train==0)}, SCAM={np.sum(y_train==1)}")
    assert X_train.shape[1] == 512, f"Expected 512-D fusion, got {X_train.shape[1]}-D"
    _log("  ✓ All sanity checks passed.")

    # ── Create DataLoaders ──────────────────────────────────────────────
    _log("\n" + "=" * 60)
    _log("CREATING DATALOADERS")
    _log("=" * 60)

    dataloaders = {}
    for split_name in ["train", "val", "test"]:
        X_t = torch.tensor(splits[split_name]["X"], dtype=torch.float32)
        y_t = torch.tensor(splits[split_name]["y"], dtype=torch.long)
        dataset = TensorDataset(X_t, y_t)
        shuffle = (split_name == "train")
        dataloaders[split_name] = DataLoader(
            dataset,
            batch_size=cfg.BATCH_SIZE,
            shuffle=shuffle,
            num_workers=0,  # Windows compatibility
            pin_memory=(device.type == "cuda"),
        )
        _log(f"  {split_name}: {len(dataset)} samples, "
                    f"{len(dataloaders[split_name])} batches")

    # ── Initialize Model ───────────────────────────────────────────────
    _log("\n" + "=" * 60)
    _log("INITIALIZING FusionMLP")
    _log("=" * 60)

    model = FusionMLP().to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    _log(f"  Total parameters:     {total_params:,}")
    _log(f"  Trainable parameters: {trainable_params:,}")
    _log(f"  Architecture: 512 → 256 → 64 → 2")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        model.parameters(),
        lr=cfg.LEARNING_RATE,
        weight_decay=cfg.WEIGHT_DECAY,
    )

    early_stopping = EarlyStopping(
        patience=cfg.EARLY_STOPPING_PATIENCE,
        mode="max",
    )

    # ── Training Loop ──────────────────────────────────────────────────
    _log("\n" + "=" * 60)
    _log("TRAINING")
    _log("=" * 60)
    _log(
        f"  lr={cfg.LEARNING_RATE}, weight_decay={cfg.WEIGHT_DECAY}, "
        f"batch_size={cfg.BATCH_SIZE}, epochs={cfg.NUM_EPOCHS}"
    )

    best_val_f1 = 0.0
    history = {"train_loss": [], "val_loss": [], "val_f1": []}

    for epoch in range(1, cfg.NUM_EPOCHS + 1):
        _log(f"\n--- Epoch {epoch}/{cfg.NUM_EPOCHS} ---")

        # Train
        train_results = train_one_epoch(
            model, dataloaders["train"], optimizer, criterion,
            device, scaler, use_amp, epoch,
        )
        history["train_loss"].append(train_results["loss"])

        # Validate
        val_results = evaluate(
            model, dataloaders["val"], criterion, device, use_amp, desc="Val",
        )
        val_f1 = val_results["f1"]
        history["val_loss"].append(val_results["loss"])
        history["val_f1"].append(val_f1)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1

        # Early stopping
        early_stopping(val_f1, model)
        if early_stopping.early_stop:
            _log(f"\nEarly stopping triggered at epoch {epoch}")
            break

    # Restore best model
    early_stopping.restore_best(model)

    # ── Save Best Model ────────────────────────────────────────────────
    _log("\n" + "=" * 60)
    _log("SAVING BEST MODEL")
    _log("=" * 60)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "config": {
            "input_dim": cfg.FUSION_EMBEDDING_DIM,
            "hidden_dim_1": cfg.HIDDEN_DIM_1,
            "hidden_dim_2": cfg.HIDDEN_DIM_2,
            "dropout_1": cfg.DROPOUT_1,
            "dropout_2": cfg.DROPOUT_2,
            "num_classes": cfg.NUM_CLASSES,
        },
        "best_val_f1": best_val_f1,
    }
    torch.save(checkpoint, cfg.BEST_MODEL_PATH)
    _log(f"  Saved to {cfg.BEST_MODEL_PATH}")
    _log(f"  Best Validation F1: {best_val_f1:.4f}")

    # ── Test Evaluation ────────────────────────────────────────────────
    _log("\n" + "=" * 60)
    _log("TEST EVALUATION")
    _log("=" * 60)

    test_results = evaluate(
        model, dataloaders["test"], criterion, device, use_amp, desc="Test",
    )

    test_y_true = np.array(test_results["labels"])
    test_y_pred = np.array(test_results["preds"])

    test_metrics = compute_metrics(test_y_true, test_y_pred)
    _log(f"\n  Test Accuracy:  {test_metrics['accuracy']:.4f}")
    _log(f"  Test Precision: {test_metrics['precision']:.4f}")
    _log(f"  Test Recall:    {test_metrics['recall']:.4f}")
    _log(f"  Test F1:        {test_metrics['f1']:.4f}")

    # Classification report
    _log("\n" + classification_report(
        test_y_true, test_y_pred,
        target_names=["LEGITIMATE", "SCAM"],
        digits=4,
    ))

    # ── Save Metrics ───────────────────────────────────────────────────
    metrics_json = {
        "best_val_f1": best_val_f1,
        "test_accuracy": test_metrics["accuracy"],
        "test_precision": test_metrics["precision"],
        "test_recall": test_metrics["recall"],
        "test_f1": test_metrics["f1"],
        "train_samples": len(splits["train"]["y"]),
        "val_samples": len(splits["val"]["y"]),
        "test_samples": len(splits["test"]["y"]),
        "total_params": total_params,
        "trainable_params": trainable_params,
    }
    metrics_path = cfg.OUTPUTS_DIR / "fusion_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics_json, f, indent=2)
    _log(f"\n  Metrics saved to {metrics_path}")

    # ── Confusion Matrix ───────────────────────────────────────────────
    cm_path = cfg.OUTPUTS_DIR / "fusion_confusion_matrix.png"
    plot_confusion_matrix(test_y_true, test_y_pred, str(cm_path))

    # ── Visualizations ─────────────────────────────────────────────────
    raw_path = cfg.OUTPUTS_DIR / "raw_embeddings.npz"
    if raw_path.exists():
        _log("\n" + "=" * 60)
        _log("GENERATING VISUALIZATIONS")
        _log("=" * 60)
        raw = np.load(raw_path)
        generate_all_visualizations(
            text_embeddings=raw["text"],
            audio_embeddings=raw["audio"],
            fusion_embeddings=raw["fusion"],
            labels=raw["y"],
            output_dir=str(cfg.OUTPUTS_DIR),
        )
    else:
        _warn(
            f"raw_embeddings.npz not found at {raw_path} — "
            "run build_fusion_dataset.py first for visualizations."
        )

    # ── Final Output ───────────────────────────────────────────────────
    _log("\n" + "=" * 60)
    _log("TRAINING COMPLETE — FINAL RESULTS")
    _log("=" * 60)
    _log(f"  Best Validation F1:  {best_val_f1:.4f}")
    _log(f"  Test Accuracy:       {test_metrics['accuracy']:.4f}")
    _log(f"  Test Precision:      {test_metrics['precision']:.4f}")
    _log(f"  Test Recall:         {test_metrics['recall']:.4f}")
    _log(f"  Test F1:             {test_metrics['f1']:.4f}")
    _log(f"  Best Model:          {cfg.BEST_MODEL_PATH}")
    _log(f"  Metrics JSON:        {metrics_path}")
    _log(f"  Confusion Matrix:    {cm_path}")
    if raw_path.exists():
        _log(f"  PCA/t-SNE PNGs:      {cfg.OUTPUTS_DIR}/")
    _log("=" * 60)


def _set_drive_env():
    """Ensure all HF/PyTorch cache paths use D: drive."""
    os.environ.setdefault("HF_HOME", "D:/Temp/huggingface_cache")
    os.environ.setdefault("TORCH_HOME", "D:/Temp/torch_cache")
    os.environ.setdefault("TMP", "D:/Temp")
    os.environ.setdefault("TEMP", "D:/Temp")
    os.makedirs("D:/Temp", exist_ok=True)


if __name__ == "__main__":
    print("=" * 60, flush=True)
    print("FUSIONMLP TRAINING — Starting", flush=True)
    print("=" * 60, flush=True)
    t_start = time.time()
    run_training()
    elapsed = time.time() - t_start
    print(f"\nTotal training time: {elapsed/60:.1f} min", flush=True)
