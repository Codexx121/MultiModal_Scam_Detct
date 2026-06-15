"""
Retraining pipeline — merges hard negatives with original dataset,
retrains from scratch, evaluates, and tests edge cases.
"""

import json
import logging
import sys
import pandas as pd
import numpy as np
import torch
from pathlib import Path
from torch.utils.data import DataLoader
from safetensors.torch import load_file
from sklearn.model_selection import train_test_split

from src.config import Config
from src.dataset import ScamDataset, analyze_token_lengths, create_datasets
from src.model import ScamClassifier, load_pretrained_tokenizer
from src.train import detect_device, compute_metrics_wrapper
from src.evaluate import evaluate_model, plot_confusion_matrix, print_classification_report

from transformers import Trainer, TrainingArguments, EarlyStoppingCallback, set_seed

logger = logging.getLogger(__name__)


def merge_datasets() -> pd.DataFrame:
    """Merge original dataset with hard negatives."""
    # Load originals
    orig = pd.read_csv(Config.TRAIN_CSV)
    logger.info(f"Original train: {len(orig)} samples ({len(orig[orig.label==0])} legit, {len(orig[orig.label==1])} scam)")

    # Load hard negatives
    hn_path = Config.PROJECT_ROOT / "hard_negatives" / "hard_negatives_merged.csv"
    if hn_path.exists():
        hn = pd.read_csv(hn_path)
        logger.info(f"Hard negatives: {len(hn)} samples ({len(hn[hn.label==0])} legit, {len(hn[hn.label==1])} scam)")

        # Combine
        merged = pd.concat([orig, hn[["text", "label"]]], ignore_index=True)
    else:
        logger.warning("No hard negatives found, using original only")
        merged = orig

    # Shuffle
    merged = merged.sample(frac=1, random_state=Config.RANDOM_SEED).reset_index(drop=True)
    logger.info(f"Merged total: {len(merged)} samples ({len(merged[merged.label==0])} legit, {len(merged[merged.label==1])} scam)")
    return merged


def resplit(merged: pd.DataFrame):
    """Stratified resplit and save CSVs."""
    train_val, test = train_test_split(merged, test_size=0.1, random_state=Config.RANDOM_SEED, stratify=merged["label"])
    train, val = train_test_split(train_val, test_size=0.1/0.9, random_state=Config.RANDOM_SEED, stratify=train_val["label"])

    train.to_csv(Config.TRAIN_CSV, index=False)
    val.to_csv(Config.VAL_CSV, index=False)
    test.to_csv(Config.TEST_CSV, index=False)

    logger.info(f"Train: {len(train)} | Val: {len(val)} | Test: {len(test)}")
    logger.info(f"  Train legit/scam: {len(train[train.label==0])}/{len(train[train.label==1])}")
    logger.info(f"  Test legit/scam:  {len(test[test.label==0])}/{len(test[test.label==1])}")


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    Config.ensure_dirs()

    # ── 1. Merge ───────────────────────────────────────────────────────
    logger.info("=" * 50)
    logger.info("STEP 1: Merge datasets")
    logger.info("=" * 50)
    merged = merge_datasets()
    resplit(merged)

    # ── 2. Token analysis ──────────────────────────────────────────────
    tokenizer = load_pretrained_tokenizer()
    texts = merged["text"].tolist()
    stats = analyze_token_lengths(texts, tokenizer)
    max_length = stats["chosen_max_length"]
    Config.MAX_LENGTH = max_length

    # ── 3. Create datasets ─────────────────────────────────────────────
    datasets = create_datasets(tokenizer, max_length)
    train_ds, val_ds, test_ds = datasets["train"], datasets["val"], datasets["test"]

    # ── 4. Hardware ────────────────────────────────────────────────────
    device, dtype, precision_str = detect_device()
    logger.info(f"Using: {device} | Precision: {precision_str}")

    # ── 5. Model ───────────────────────────────────────────────────────
    set_seed(Config.RANDOM_SEED)
    model = ScamClassifier()
    model.to(device)

    # ── 6. Training args ───────────────────────────────────────────────
    grad_accum = max(1, 32 // Config.BATCH_SIZE)
    total_steps = Config.NUM_EPOCHS * len(train_ds) // (Config.BATCH_SIZE * grad_accum)
    warmup_steps = int(total_steps * Config.WARMUP_RATIO)

    train_args = TrainingArguments(
        output_dir=str(Config.CHECKPOINT_DIR),
        do_train=True, do_eval=True,
        eval_strategy="epoch", save_strategy="epoch", logging_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_f1", greater_is_better=True,
        save_total_limit=3,
        num_train_epochs=Config.NUM_EPOCHS,
        per_device_train_batch_size=Config.BATCH_SIZE,
        per_device_eval_batch_size=Config.BATCH_SIZE * 2,
        gradient_accumulation_steps=grad_accum,
        learning_rate=Config.LEARNING_RATE,
        weight_decay=Config.WEIGHT_DECAY,
        warmup_steps=warmup_steps,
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

    # ── 7. Train ───────────────────────────────────────────────────────
    trainer = Trainer(
        model=model, args=train_args,
        train_dataset=train_ds, eval_dataset=val_ds,
        processing_class=tokenizer,
        compute_metrics=compute_metrics_wrapper,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=Config.EARLY_STOPPING_PATIENCE)],
    )

    logger.info("\n" + "=" * 50)
    logger.info("TRAINING")
    logger.info("=" * 50)
    trainer.train()

    # ── 8. Save ────────────────────────────────────────────────────────
    logger.info(f"Saving to {Config.BEST_MODEL_DIR}")
    trainer.save_model(str(Config.BEST_MODEL_DIR))
    tokenizer.save_pretrained(str(Config.BEST_MODEL_DIR))

    cfg = {}
    for k, v in Config.__dict__.items():
        if k.startswith("_") or callable(v) or isinstance(v, classmethod):
            continue
        cfg[k] = str(v) if isinstance(v, Path) else v
    cfg["max_length"] = max_length
    cfg["total_samples"] = len(merged)
    with open(Config.BEST_MODEL_DIR / "training_config.json", "w") as f:
        json.dump(cfg, f, indent=2)

    # ── 9. Evaluate ────────────────────────────────────────────────────
    logger.info("\n" + "=" * 50)
    logger.info("EVALUATION")
    logger.info("=" * 50)

    val_metrics = evaluate_model(trainer, val_ds, "Validation")
    test_metrics = evaluate_model(trainer, test_ds, "Test")

    all_metrics = {"validation": val_metrics, "test": test_metrics}
    with open(Config.OUTPUTS_DIR / "metrics.json", "w") as f:
        json.dump(all_metrics, f, indent=2)

    # ── 10. Edge case test ─────────────────────────────────────────────
    logger.info("\n" + "=" * 50)
    logger.info("EDGE CASE TEST (Case 2 — legitimate bank fraud alert)")
    logger.info("=" * 50)

    case2 = (
        "Hello, this is the fraud department from your bank. "
        "We detected suspicious activity on your account. "
        "For security reasons, we will never ask for your password or OTP over the phone. "
        "Please visit your nearest branch or use the official banking application if you need assistance."
    )
    enc = tokenizer(case2, truncation=True, padding="max_length", max_length=max_length, return_tensors="pt")
    with torch.no_grad():
        probs = model.predict_proba(enc["input_ids"].to(device), enc["attention_mask"].to(device))
    scam_p = float(probs[0, 1])
    legit_p = float(probs[0, 0])
    pred = "SCAM" if scam_p > 0.5 else "LEGITIMATE"
    logger.info(f"  Case 2 prediction: {pred} | SCAM={scam_p:.4f} LEGIT={legit_p:.4f}")
    if pred == "LEGITIMATE":
        logger.info("  ✅ FIXED! Model now correctly identifies the legitimate bank alert.")
    else:
        logger.info("  ❌ Still misclassified. Need more hard negatives or different approach.")

    logger.info("\n✅ Retraining complete!")


if __name__ == "__main__":
    main()
