"""
Batch audio inference for scam detection.

Usage:
    python batch_audio_inference.py path/to/folder --output predictions.csv

Input:
    Folder containing WAV files (scanned recursively).

Output:
    predictions.csv with columns: filename, prediction, scam_probability
"""

import os
import sys
import logging
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import path_cfg, audio_cfg
from data.preprocessing import load_and_preprocess
from data.features import extract_mfcc_features
from training.train import load_checkpoint
from training.utils import detect_device

logger = logging.getLogger(__name__)


def find_wav_files(folder: str) -> list:
    """
    Recursively find all WAV files in a folder.

    Args:
        folder: Root folder to scan.

    Returns:
        List of full file paths.
    """
    wav_files = []
    for dirpath, _, filenames in os.walk(folder):
        for fname in filenames:
            if fname.lower().endswith(".wav"):
                wav_files.append(os.path.join(dirpath, fname))
    return sorted(wav_files)


def run_batch_inference(
    input_folder: str,
    output_csv: str = "predictions.csv",
    checkpoint_dir: str = None,
    batch_size: int = 16,
):
    """
    Run batch inference on all WAV files in a folder.

    Args:
        input_folder: Path to folder containing WAV files.
        output_csv: Path for the output CSV.
        checkpoint_dir: Directory with best_model.pt.
        batch_size: Processing batch size.
    """
    if checkpoint_dir is None:
        checkpoint_dir = path_cfg.best_model_dir

    if not os.path.isdir(input_folder):
        logger.error(f"Folder not found: {input_folder}")
        sys.exit(1)

    if not os.path.exists(os.path.join(checkpoint_dir, "best_model.pt")):
        logger.error(f"Model checkpoint not found in {checkpoint_dir}")
        sys.exit(1)

    # --- Find files ---
    wav_files = find_wav_files(input_folder)
    if not wav_files:
        logger.error(f"No WAV files found in {input_folder}")
        sys.exit(1)
    logger.info(f"Found {len(wav_files)} WAV files")

    # --- Device ---
    device = detect_device()

    # --- Load model ---
    logger.info("Loading model...")
    model, info = load_checkpoint(checkpoint_dir, device)
    model.eval()

    # --- Process ---
    results = []

    for i in tqdm(range(0, len(wav_files), batch_size), desc="Batch Inference"):
        batch_paths = wav_files[i:i + batch_size]
        batch_features = []

        for fpath in batch_paths:
            try:
                waveform = load_and_preprocess(fpath)
                features = extract_mfcc_features(waveform)
                batch_features.append(features)
            except Exception as e:
                logger.warning(f"Skipping {fpath}: {e}")
                continue

        if not batch_features:
            continue

        # Pad to max T in batch
        max_t = max(f.shape[-1] for f in batch_features)
        padded = []
        for feat in batch_features:
            t = feat.shape[-1]
            if t < max_t:
                pad = torch.zeros((feat.shape[0], feat.shape[1], max_t - t), dtype=feat.dtype)
                feat = torch.cat([feat, pad], dim=-1)
            padded.append(feat)

        batch_tensor = torch.stack(padded, dim=0).to(device)  # (B, 3, 40, max_T)

        with torch.no_grad():
            logits = model(batch_tensor)
            probs = F.softmax(logits, dim=1).cpu().numpy()

        for j, fpath in enumerate(batch_paths[:len(probs)]):
            results.append({
                "filename": os.path.basename(fpath),
                "prediction": "SCAM" if probs[j][1] >= 0.5 else "LEGITIMATE",
                "scam_probability": round(float(probs[j][1]), 6),
            })

    # --- Save ---
    df = pd.DataFrame(results)
    df.to_csv(output_csv, index=False)
    logger.info(f"Saved {len(df)} predictions to {output_csv}")

    # Summary
    scam_count = (df["prediction"] == "SCAM").sum()
    legit_count = (df["prediction"] == "LEGITIMATE").sum()
    print(f"\nBatch complete: {scam_count} SCAM, {legit_count} LEGITIMATE out of {len(df)} files")


def main():
    parser = argparse.ArgumentParser(
        description="Audio Scam Detection — Batch Inference"
    )
    parser.add_argument(
        "input_folder",
        type=str,
        help="Path to folder containing WAV files.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="predictions.csv",
        help="Output CSV file path (default: predictions.csv).",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint directory (default: checkpoints/audio_best_model).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size for processing (default: 16).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    run_batch_inference(args.input_folder, args.output, args.checkpoint, args.batch_size)


if __name__ == "__main__":
    main()
