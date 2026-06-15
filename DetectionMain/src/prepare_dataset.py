"""
Dataset preparation script.

Reads all transcript .txt files from the legitimate/ and scam/ directories,
infers labels from filenames, splits stratified into train/val/test,
and saves CSV files.
"""

import logging
import re
from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import Config

logger = logging.getLogger(__name__)


def infer_label_from_filename(filename: str) -> int:
    """
    Infer the class label from the filename.

    Rules:
      - If the filename (lowercased) contains 'legit' → label 0 (legitimate).
      - If the filename (lowercased) contains 'scam' → label 1 (scam).

    Args:
        filename: Name of the transcript file (e.g. 'tts_test001_legit.txt').

    Returns:
        0 for legitimate, 1 for scam.

    Raises:
        ValueError: If the label cannot be inferred.
    """
    name_lower = filename.lower()
    if "legit" in name_lower:
        return 0
    if "scam" in name_lower:
        return 1
    raise ValueError(
        f"Cannot infer label from filename '{filename}'. "
        "Expected 'legit' or 'scam' in the name."
    )


def read_transcript(filepath: Path) -> str:
    """
    Read a transcript file and return its text content with normalized whitespace.

    No stopword removal, stemming, or lemmatization is performed.
    Dialogue structure is preserved.

    Args:
        filepath: Path to the .txt transcript file.

    Returns:
        Cleaned transcript text.
    """
    text = filepath.read_text(encoding="utf-8", errors="replace")
    # Normalize whitespace: collapse multiple spaces/newlines into single space,
    # then strip leading/trailing whitespace.
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_dataset() -> pd.DataFrame:
    """
    Load all transcripts from the legitimate and scam directories.

    Returns:
        DataFrame with columns ['text', 'label'].
    """
    records = []

    # Process legitimate transcripts
    legit_dir: Path = Config.LEGITIMATE_DIR
    if not legit_dir.exists():
        raise FileNotFoundError(f"Legitimate directory not found: {legit_dir}")
    for filepath in sorted(legit_dir.glob("*.txt")):
        text = read_transcript(filepath)
        label = infer_label_from_filename(filepath.name)
        records.append({"text": text, "label": label})

    # Process scam transcripts
    scam_dir: Path = Config.SCAM_DIR
    if not scam_dir.exists():
        raise FileNotFoundError(f"Scam directory not found: {scam_dir}")
    for filepath in sorted(scam_dir.glob("*.txt")):
        text = read_transcript(filepath)
        label = infer_label_from_filename(filepath.name)
        records.append({"text": text, "label": label})

    df = pd.DataFrame(records)
    # Shuffle the entire dataset
    df = df.sample(frac=1, random_state=Config.RANDOM_SEED).reset_index(drop=True)

    return df


def split_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Perform a stratified train / validation / test split.

    Splits: 80% train, 10% validation, 10% test.

    Args:
        df: Full dataset with 'text' and 'label' columns.

    Returns:
        (train_df, val_df, test_df)
    """
    # First split: separate out test set
    train_val, test_df = train_test_split(
        df,
        test_size=Config.TEST_SPLIT,
        random_state=Config.RANDOM_SEED,
        stratify=df["label"],
    )

    # Second split: separate validation from train
    val_ratio = Config.VAL_SPLIT / (Config.TRAIN_SPLIT + Config.VAL_SPLIT)
    train_df, val_df = train_test_split(
        train_val,
        test_size=val_ratio,
        random_state=Config.RANDOM_SEED,
        stratify=train_val["label"],
    )

    return train_df, val_df, test_df


def print_dataset_stats(train_df: pd.DataFrame, val_df: pd.DataFrame,
                        test_df: pd.DataFrame, full_df: pd.DataFrame) -> None:
    """Print dataset statistics."""
    logger.info("=" * 50)
    logger.info("DATASET STATISTICS")
    logger.info("=" * 50)
    logger.info(f"Total samples:       {len(full_df)}")
    logger.info(f"Class distribution:")
    for label_name, label_id in Config.LABEL_MAP.items():
        count = (full_df["label"] == label_id).sum()
        pct = count / len(full_df) * 100
        logger.info(f"  {label_name:12s} ({label_id}): {count:5d} ({pct:.1f}%)")
    logger.info(f"Train size:          {len(train_df)}")
    logger.info(f"Validation size:     {len(val_df)}")
    logger.info(f"Test size:           {len(test_df)}")
    logger.info("=" * 50)


def save_splits(train_df: pd.DataFrame, val_df: pd.DataFrame,
                test_df: pd.DataFrame) -> None:
    """Save train/val/test splits to CSV."""
    train_df.to_csv(Config.TRAIN_CSV, index=False)
    val_df.to_csv(Config.VAL_CSV, index=False)
    test_df.to_csv(Config.TEST_CSV, index=False)
    logger.info(f"Saved train.csv   → {Config.TRAIN_CSV}")
    logger.info(f"Saved val.csv     → {Config.VAL_CSV}")
    logger.info(f"Saved test.csv    → {Config.TEST_CSV}")


def main() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Run the full dataset preparation pipeline.

    Returns:
        (train_df, val_df, test_df)
    """
    logger.info("Loading dataset...")
    full_df = load_dataset()
    logger.info(f"Loaded {len(full_df)} total samples.")

    logger.info("Splitting dataset (stratified)...")
    train_df, val_df, test_df = split_dataset(full_df)

    print_dataset_stats(train_df, val_df, test_df, full_df)

    save_splits(train_df, val_df, test_df)

    return train_df, val_df, test_df


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    Config.ensure_dirs()
    main()
