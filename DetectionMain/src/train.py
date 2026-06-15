"""
Training script for the scam call text classifier.

Handles:
  - Device detection (CUDA, BF16/FP16/FP32)
  - Token analysis & max_length selection
  - Training with Hugging Face Trainer
  - Early stopping based on validation F1
  - Best model checkpoint loading
"""

import json
import logging
import os
import sys
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import torch
from transformers import (
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

from src.config import Config
from src.dataset import ScamDataset, analyze_token_lengths, create_datasets
from src.evaluate import compute_metrics, evaluate_model
from src.model import ScamClassifier, load_pretrained_tokenizer

logger = logging.getLogger(__name__)


def detect_device() -> Tuple[torch.device, Optional[torch.dtype], str]:
    """
    Detect available hardware and choose the best precision.

    Priority:
      1. CUDA + BF16 (if Ampere+ GPU supports it)
      2. CUDA + FP16
      3. CPU + FP32

    Returns:
        (device, mixed_precision_dtype, precision_string)
    """
    print("\n" + "=" * 50)
    print("HARDWARE DETECTION")
    print("=" * 50)

    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        cuda_version = torch.version.cuda
        print(f"Device:    {gpu_name}")
        print(f"CUDA:      True (v{cuda_version})")

        # Check BF16 support (Ampere+ GPUs: compute capability >= 8.0)
        bf16_supported = torch.cuda.is_bf16_supported()
        if bf16_supported:
            print("BF16:      True — using mixed precision (bf16)")
            return device, torch.bfloat16, "bf16"
        else:
            print("BF16:      False — using mixed precision (fp16)")
            return device, torch.float16, "fp16"
    else:
        device = torch.device("cpu")
        print("Device:    CPU")
        print("CUDA:      False")
        print("BF16:      False — using full precision (fp32)")
        return device, None, "fp32"


def compute_gradient_accumulation_steps(
    total_samples: int,
    batch_size: int = Config.BATCH_SIZE,
    target_batch_size: int = 32,
) -> int:
    """
    Compute gradient accumulation steps to simulate a larger effective batch size.

    Args:
        total_samples: Total number of training samples.
        batch_size: Per-device batch size.
        target_batch_size: Desired effective batch size.

    Returns:
        Number of gradient accumulation steps (at least 1).
    """
    steps = max(1, target_batch_size // batch_size)
    logger.info(f"Gradient accumulation steps: {steps} "
                f"(batch_size={batch_size}, effective_batch_size={batch_size * steps})")
    return steps


def compute_metrics_wrapper(
    eval_pred: Tuple[np.ndarray, np.ndarray],
) -> Dict[str, float]:
    """
    Wrapper for the Hugging Face Trainer's compute_metrics callback.

    Args:
        eval_pred: Tuple of (predictions, labels).

    Returns:
        Dict of metric names to values.
    """
    predictions, labels = eval_pred
    return compute_metrics(predictions, labels)


class BestModelCallback:
    """
    Tracks the best model checkpoint based on validation F1 score.

    After training completes, loads the best checkpoint into the model.
    """

    def __init__(self, trainer: Trainer) -> None:
        self.trainer = trainer
        self.best_metric = -float("inf")
        self.best_checkpoint = None

    def __call__(self, args, state, control, **kwargs):
        """Called at the end of each logging step."""
        if state.log_history:
            for entry in state.log_history:
                if "eval_f1" in entry:
                    current_f1 = entry["eval_f1"]
                    if current_f1 > self.best_metric:
                        self.best_metric = current_f1
                        # The Trainer saves checkpoints automatically;
                        # we track the best step.
                        self.best_checkpoint = state.best_model_checkpoint

    def load_best(self) -> None:
        """Load the best checkpoint into the model."""
        if self.best_checkpoint is not None:
            logger.info(f"Loading best model from checkpoint: {self.best_checkpoint}")
            # The Hugging Face Trainer already handles best model loading
            # via load_best_model_at_end=True, so this is a safety net.
        else:
            logger.warning("No best checkpoint found; using final model.")


def train() -> Tuple[ScamClassifier, Trainer]:
    """
    Run the full training pipeline.

    Steps:
      1. Detect hardware and precision.
      2. Prepare dataset (if CSVs don't exist, run prepare_dataset.py).
      3. Analyze token lengths and set max_length.
      4. Initialize model, tokenizer, and training arguments.
      5. Train with early stopping.
      6. Evaluate on validation and test sets.
      7. Save metrics.

    Returns:
        (model, trainer)
    """
    # ── 1. Device Detection ─────────────────────────────────────────────
    device, mixed_precision_dtype, precision_str = detect_device()
    print(f"Using device: {device} (precision: {precision_str})\n")

    # ── 2. Dataset Preparation ──────────────────────────────────────────
    if not Config.TRAIN_CSV.exists():
        logger.info("CSV files not found. Running dataset preparation...")
        from src.prepare_dataset import main as prepare_main
        prepare_main()

    # ── 3. Token Analysis ───────────────────────────────────────────────
    tokenizer = load_pretrained_tokenizer()
    # Read full dataset for token analysis
    import pandas as pd
    full_train_df = pd.read_csv(Config.TRAIN_CSV)
    all_texts = full_train_df["text"].tolist()

    token_stats = analyze_token_lengths(all_texts, tokenizer)
    max_length = token_stats["chosen_max_length"]
    Config.MAX_LENGTH = max_length  # Update global config

    # ── 4. Create Datasets ──────────────────────────────────────────────
    datasets = create_datasets(tokenizer, max_length)
    train_dataset = datasets["train"]
    val_dataset = datasets["val"]
    test_dataset = datasets["test"]

    # ── 5. Gradient Accumulation ────────────────────────────────────────
    grad_accum_steps = compute_gradient_accumulation_steps(len(train_dataset))

    # ── 6. Initialize Model ─────────────────────────────────────────────
    set_seed(Config.RANDOM_SEED)
    model = ScamClassifier()
    model.to(device)

    # ── 7. Training Arguments ───────────────────────────────────────────
    training_args = TrainingArguments(
        output_dir=str(Config.CHECKPOINT_DIR),
        do_train=True,
        do_eval=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_f1",
        greater_is_better=True,
        save_total_limit=5,
        num_train_epochs=Config.NUM_EPOCHS,
        per_device_train_batch_size=Config.BATCH_SIZE,
        per_device_eval_batch_size=Config.BATCH_SIZE * 2,
        gradient_accumulation_steps=grad_accum_steps,
        learning_rate=Config.LEARNING_RATE,
        weight_decay=Config.WEIGHT_DECAY,
        warmup_steps=int(Config.NUM_EPOCHS * len(train_dataset) / (Config.BATCH_SIZE * grad_accum_steps) * Config.WARMUP_RATIO),
        max_grad_norm=Config.MAX_GRAD_NORM,
        fp16=(precision_str == "fp16"),
        bf16=(precision_str == "bf16"),
        dataloader_num_workers=0,
        seed=Config.RANDOM_SEED,
        data_seed=Config.RANDOM_SEED,
        remove_unused_columns=False,
        report_to=[],
        logging_first_step=True,
    )

    # ── 8. Trainer ──────────────────────────────────────────────────────
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
        compute_metrics=compute_metrics_wrapper,
        callbacks=[
            EarlyStoppingCallback(
                early_stopping_patience=Config.EARLY_STOPPING_PATIENCE,
                early_stopping_threshold=0.001,
            ),
        ],
    )

    # ── 9. Train ────────────────────────────────────────────────────────
    logger.info("=" * 50)
    logger.info("STARTING TRAINING")
    logger.info("=" * 50)
    trainer.train()

    # ── 10. Save Best Model ─────────────────────────────────────────────
    logger.info(f"Saving best model to {Config.BEST_MODEL_DIR}...")
    trainer.save_model(str(Config.BEST_MODEL_DIR))
    tokenizer.save_pretrained(str(Config.BEST_MODEL_DIR))

    # Save training config alongside model
    config_path = Config.BEST_MODEL_DIR / "training_config.json"
    with open(config_path, "w") as f:
        json.dump(Config.to_dict(), f, indent=2)
    logger.info(f"Training config saved to {config_path}")

    # ── 11. Evaluate ────────────────────────────────────────────────────
    logger.info("\n" + "=" * 50)
    logger.info("EVALUATION")
    logger.info("=" * 50)

    # Validation set evaluation
    val_metrics = evaluate_model(trainer, val_dataset, "Validation")
    # Test set evaluation
    test_metrics = evaluate_model(trainer, test_dataset, "Test")

    # ── 12. Save Metrics ────────────────────────────────────────────────
    all_metrics = {"validation": val_metrics, "test": test_metrics}
    metrics_path = Config.OUTPUTS_DIR / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(all_metrics, f, indent=2)
    logger.info(f"Metrics saved to {metrics_path}")

    print("\n" + "=" * 50)
    print("TRAINING COMPLETE")
    print("=" * 50)

    return model, trainer


def main() -> None:
    """Entry point."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(
                Config.OUTPUTS_DIR / "training.log", mode="w", encoding="utf-8"
            ),
        ],
    )
    Config.ensure_dirs()
    train()


if __name__ == "__main__":
    main()
