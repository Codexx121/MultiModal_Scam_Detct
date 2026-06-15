"""
Finalization script — saves best checkpoint, evaluates on test set, generates outputs.
Run after training completes.
"""

import json
import logging
import sys
import shutil
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.config import Config
from src.dataset import ScamDataset
from src.evaluate import compute_metrics, print_classification_report, plot_confusion_matrix, evaluate_loader
from src.model import ScamClassifier, load_pretrained_tokenizer

logger = logging.getLogger(__name__)


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    Config.ensure_dirs()

    # Best checkpoint from training
    best_ckpt = Config.CHECKPOINT_DIR / "checkpoint-330"
    if not best_ckpt.exists():
        logger.error(f"Checkpoint not found: {best_ckpt}")
        sys.exit(1)

    # Copy to best_model dir
    logger.info(f"Copying best checkpoint to {Config.BEST_MODEL_DIR}")
    if Config.BEST_MODEL_DIR.exists():
        shutil.rmtree(Config.BEST_MODEL_DIR)
    shutil.copytree(best_ckpt, Config.BEST_MODEL_DIR)

    # Save training config
    config_path = Config.BEST_MODEL_DIR / "training_config.json"
    cfg_dict = {}
    for k, v in Config.__dict__.items():
        if k.startswith("_") or callable(v) or isinstance(v, classmethod):
            continue
        cfg_dict[k] = str(v) if isinstance(v, Path) else v
    cfg_dict["max_length"] = 512  # determined by token analysis
    with open(config_path, "w") as f:
        json.dump(cfg_dict, f, indent=2)
    logger.info(f"Config saved to {config_path}")

    # Load model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_pretrained_tokenizer(str(Config.BEST_MODEL_DIR))
    model = ScamClassifier()
    from safetensors.torch import load_file
    state_dict = load_file(str(Config.BEST_MODEL_DIR / "model.safetensors"))
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    # Evaluate on test set
    test_df = pd.read_csv(Config.TEST_CSV)
    test_dataset = ScamDataset(test_df, tokenizer, max_length=Config.MAX_LENGTH)
    test_loader = DataLoader(test_dataset, batch_size=Config.BATCH_SIZE * 2, shuffle=False)

    logger.info("\n" + "=" * 50)
    logger.info("TEST SET EVALUATION")
    logger.info("=" * 50)

    # Collect predictions
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = torch.argmax(outputs["logits"], dim=1)
            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    import numpy as np
    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)

    metrics = compute_metrics(all_preds, all_labels)
    logger.info(f"Test Accuracy:  {metrics['accuracy']:.4f}")
    logger.info(f"Test Precision: {metrics['precision']:.4f}")
    logger.info(f"Test Recall:    {metrics['recall']:.4f}")
    logger.info(f"Test F1:        {metrics['f1']:.4f}")

    print_classification_report(all_preds, all_labels, title="Test Classification Report")
    plot_confusion_matrix(all_preds, all_labels, title="Confusion Matrix — Test Set")

    # Save metrics
    all_metrics = {
        "test_accuracy": metrics["accuracy"],
        "test_precision": metrics["precision"],
        "test_recall": metrics["recall"],
        "test_f1": metrics["f1"],
    }
    with open(Config.OUTPUTS_DIR / "metrics.json", "w") as f:
        json.dump(all_metrics, f, indent=2)
    logger.info(f"\nMetrics saved to {Config.OUTPUTS_DIR / 'metrics.json'}")
    logger.info("Done!")


if __name__ == "__main__":
    main()
