"""
PyTorch Dataset and DataModule for the scam classification task.

Wraps the CSV data into a torch Dataset compatible with the Hugging Face Trainer.
"""

import logging
from typing import Dict, List, Optional

import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer

from src.config import Config

logger = logging.getLogger(__name__)


class ScamDataset(Dataset):
    """
    PyTorch Dataset for scam call transcripts.

    Tokenizes text on-the-fly (or pre-tokenized) using the MiniLM tokenizer.
    """

    def __init__(
        self,
        dataframe: pd.DataFrame,
        tokenizer: PreTrainedTokenizer,
        max_length: int = Config.MAX_LENGTH,
    ) -> None:
        """
        Args:
            dataframe: DataFrame with 'text' and 'label' columns.
            tokenizer: Hugging Face tokenizer (from MiniLM).
            max_length: Maximum token sequence length.
        """
        self.texts = dataframe["text"].tolist()
        self.labels = dataframe["label"].tolist()
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text = str(self.texts[idx])
        label = self.labels[idx]

        # Tokenize with MiniLM tokenizer
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long),
        }


def analyze_token_lengths(
    texts: List[str],
    tokenizer: PreTrainedTokenizer,
) -> dict:
    """
    Analyze token length distribution across the dataset.

    Computes mean, median, 95th percentile, and max token counts.
    Uses this to select an appropriate max_length (256 or 512).

    Args:
        texts: List of transcript strings.
        tokenizer: Hugging Face tokenizer.

    Returns:
        Dict with 'mean', 'median', 'p95', 'max', 'chosen_max_length'.
    """
    import numpy as np

    logger.info("Analyzing token lengths across the dataset...")
    lengths = []
    for text in texts:
        tokens = tokenizer.encode(text, truncation=False)
        lengths.append(len(tokens))

    lengths_arr = np.array(lengths)
    mean_tokens = float(np.mean(lengths_arr))
    median_tokens = float(np.median(lengths_arr))
    p95_tokens = float(np.percentile(lengths_arr, 95))
    max_tokens = int(np.max(lengths_arr))

    # Auto-choose max_length
    if p95_tokens <= 256:
        chosen_max_length = 256
    else:
        chosen_max_length = 512

    logger.info(f"Mean token count:      {mean_tokens:.1f}")
    logger.info(f"Median token count:    {median_tokens:.1f}")
    logger.info(f"95th percentile:       {p95_tokens:.1f}")
    logger.info(f"Maximum token count:   {max_tokens}")
    logger.info(f"Chosen max_length:     {chosen_max_length}")

    return {
        "mean": mean_tokens,
        "median": median_tokens,
        "p95": p95_tokens,
        "max": max_tokens,
        "chosen_max_length": chosen_max_length,
    }


def create_datasets(
    tokenizer: PreTrainedTokenizer,
    max_length: Optional[int] = None,
) -> Dict[str, ScamDataset]:
    """
    Create train, validation, and test datasets from CSV files.

    Args:
        tokenizer: Hugging Face tokenizer.
        max_length: Max sequence length. If None, uses Config.MAX_LENGTH.

    Returns:
        Dict with keys 'train', 'val', 'test' mapping to ScamDataset instances.
    """
    if max_length is None:
        max_length = Config.MAX_LENGTH

    train_df = pd.read_csv(Config.TRAIN_CSV)
    val_df = pd.read_csv(Config.VAL_CSV)
    test_df = pd.read_csv(Config.TEST_CSV)

    logger.info(f"Loading datasets (max_length={max_length})...")
    logger.info(f"  Train: {len(train_df)} samples")
    logger.info(f"  Val:   {len(val_df)} samples")
    logger.info(f"  Test:  {len(test_df)} samples")

    return {
        "train": ScamDataset(train_df, tokenizer, max_length),
        "val": ScamDataset(val_df, tokenizer, max_length),
        "test": ScamDataset(test_df, tokenizer, max_length),
    }
