"""
Embedding extraction script.

Loads the trained MiniLM encoder (without classifier head) and extracts
384-dimensional embeddings for each transcript.

These embeddings can be used for:
  - Multimodal fusion with audio features (128-D)
  - Downstream tasks (clustering, similarity search, etc.)

Output shape: (num_transcripts, 384)
Saved as:    embeddings.npy
"""

import logging
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import Config
from src.dataset import ScamDataset
from src.inference import load_model_and_tokenizer

logger = logging.getLogger(__name__)


@torch.no_grad()
def extract_embeddings(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> np.ndarray:
    """
    Extract 384-D embeddings for all samples in a DataLoader.

    Uses the model's encode() method, which bypasses the classification head.

    Args:
        model: ScamClassifier model.
        dataloader: DataLoader yielding input_ids, attention_mask.
        device: Torch device.

    Returns:
        Array of shape (num_samples, 384).
    """
    model.eval()
    all_embeddings = []

    for batch in tqdm(dataloader, desc="Extracting embeddings"):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        embeddings = model.encode(input_ids, attention_mask)  # (batch, 384)
        all_embeddings.append(embeddings.cpu().numpy())

    return np.concatenate(all_embeddings, axis=0)


def main():
    """Extract embeddings for train, val, and test sets and save to .npy files."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    Config.ensure_dirs()

    # Load model (without classifier — encode() method already strips it)
    model, tokenizer, device = load_model_and_tokenizer()

    # Load datasets
    import pandas as pd

    for split_name in ["train", "val", "test"]:
        csv_path = getattr(Config, f"{split_name.upper()}_CSV")
        if not csv_path.exists():
            logger.warning(f"{csv_path} not found. Skipping {split_name}.")
            continue

        df = pd.read_csv(csv_path)
        dataset = ScamDataset(df, tokenizer, max_length=Config.MAX_LENGTH)
        dataloader = DataLoader(
            dataset,
            batch_size=Config.BATCH_SIZE * 2,
            shuffle=False,
        )

        logger.info(f"Extracting embeddings for {split_name} set "
                    f"({len(dataset)} samples)...")
        embeddings = extract_embeddings(model, dataloader, device)
        logger.info(f"  Embedding shape: {embeddings.shape}")

        save_path = Config.OUTPUTS_DIR / f"embeddings_{split_name}.npy"
        np.save(save_path, embeddings)
        logger.info(f"  Saved to {save_path}")

    # Also extract embeddings for a single file if provided
    if len(sys.argv) >= 2:
        file_path = Path(sys.argv[1])
        if file_path.exists():
            text = file_path.read_text(encoding="utf-8", errors="replace")
            encoding = tokenizer(
                text,
                truncation=True,
                padding="max_length",
                max_length=Config.MAX_LENGTH,
                return_tensors="pt",
            )
            input_ids = encoding["input_ids"].to(device)
            attention_mask = encoding["attention_mask"].to(device)
            embedding = model.encode(input_ids, attention_mask)
            logger.info(f"\nSingle file embedding shape: {embedding.shape}")
            logger.info(f"Embedding (first 10 dims): {embedding[0, :10].cpu().numpy()}")


if __name__ == "__main__":
    main()
