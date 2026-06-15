"""
Batch inference script for scam call classification.

Processes all .txt files in a given folder and saves predictions to a CSV.

Usage:
    python src/batch_inference.py path/to/folder

Output:
    predictions.csv with columns: filename, prediction, scam_probability
"""

import logging
import sys
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

from src.config import Config
from src.inference import load_model_and_tokenizer, predict_transcript

logger = logging.getLogger(__name__)


def batch_predict(
    input_folder: Path,
    output_csv: Path = None,
) -> pd.DataFrame:
    """
    Run inference on all .txt files in a folder.

    Args:
        input_folder: Directory containing .txt transcript files.
        output_csv: Path to save the predictions CSV.
                    If None, saves to input_folder / 'predictions.csv'.

    Returns:
        DataFrame with columns: filename, prediction, scam_probability.
    """
    if not input_folder.exists():
        raise FileNotFoundError(f"Input folder not found: {input_folder}")

    # Gather all .txt files
    txt_files = sorted(input_folder.glob("*.txt"))
    if not txt_files:
        raise FileNotFoundError(f"No .txt files found in {input_folder}")

    logger.info(f"Found {len(txt_files)} transcript files in {input_folder}")

    # Load model once
    model, tokenizer, device = load_model_and_tokenizer()

    # Run inference on each file
    results = []
    for filepath in tqdm(txt_files, desc="Inferring"):
        text = filepath.read_text(encoding="utf-8", errors="replace")
        try:
            result = predict_transcript(text, model, tokenizer, device)
            results.append({
                "filename": filepath.name,
                "prediction": result["prediction"],
                "scam_probability": round(result["scam_probability"], 6),
            })
        except Exception as e:
            logger.warning(f"Error processing {filepath.name}: {e}")
            results.append({
                "filename": filepath.name,
                "prediction": "ERROR",
                "scam_probability": -1.0,
            })

    df = pd.DataFrame(results)

    # Save
    if output_csv is None:
        output_csv = input_folder / "predictions.csv"
    df.to_csv(output_csv, index=False)
    logger.info(f"Predictions saved to {output_csv}")

    # Print summary
    if "prediction" in df.columns:
        scam_count = (df["prediction"] == "SCAM").sum()
        legit_count = (df["prediction"] == "LEGITIMATE").sum()
        logger.info(f"Summary: {scam_count} SCAM, {legit_count} LEGITIMATE, "
                    f"{len(df) - scam_count - legit_count} ERRORS")

    return df


def main():
    """Command-line entry point."""
    if len(sys.argv) < 2:
        print("Usage: python src/batch_inference.py path/to/folder")
        sys.exit(1)

    input_folder = Path(sys.argv[1])
    output_csv = None
    if len(sys.argv) >= 3:
        output_csv = Path(sys.argv[2])

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    Config.ensure_dirs()

    batch_predict(input_folder, output_csv)


if __name__ == "__main__":
    main()
