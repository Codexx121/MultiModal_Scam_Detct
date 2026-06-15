"""
Extract 128-dimensional audio embeddings from a folder of WAV files.

Usage:
    python extract_audio_embeddings.py path/to/folder --output embeddings.npy

The encoder is loaded independently (no classification head).
Produces (N, 128) embeddings suitable for fusion with MiniLM text embeddings.
"""

import os
import sys
import logging
import argparse

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import path_cfg
from data.preprocessing import load_and_preprocess
from data.features import extract_mfcc_features
from models.audio_encoder import AudioEncoder
from training.train import load_checkpoint
from training.utils import detect_device

logger = logging.getLogger(__name__)


def find_wav_files(folder: str) -> list:
    """Recursively find all WAV files in a folder."""
    wav_files = []
    for dirpath, _, filenames in os.walk(folder):
        for fname in filenames:
            if fname.lower().endswith(".wav"):
                wav_files.append(os.path.join(dirpath, fname))
    return sorted(wav_files)


def extract_embeddings(
    input_folder: str,
    output_path: str = None,
    checkpoint_dir: str = None,
    batch_size: int = 16,
) -> np.ndarray:
    """
    Extract 128-D embeddings for all WAV files in a folder using the encoder only.

    Args:
        input_folder: Path to folder containing WAV files.
        output_path: Path to save the .npy file (default: outputs/audio_embeddings.npy).
        checkpoint_dir: Directory with best_model.pt.
        batch_size: Processing batch size.

    Returns:
        Numpy array of shape (N, 128).
    """
    if checkpoint_dir is None:
        checkpoint_dir = path_cfg.best_model_dir
    if output_path is None:
        output_path = path_cfg.embeddings_npy

    if not os.path.isdir(input_folder):
        logger.error(f"Folder not found: {input_folder}")
        sys.exit(1)

    # --- Find files ---
    wav_files = find_wav_files(input_folder)
    if not wav_files:
        logger.error(f"No WAV files found in {input_folder}")
        sys.exit(1)
    logger.info(f"Found {len(wav_files)} WAV files")

    # --- Device ---
    device = detect_device()

    # --- Load encoder only ---
    logger.info("Loading encoder from checkpoint...")
    model, info = load_checkpoint(checkpoint_dir, device)
    encoder = model.encoder
    encoder.eval()

    # --- Extract ---
    all_embeddings = []
    file_order = []

    for i in tqdm(range(0, len(wav_files), batch_size), desc="Extracting Embeddings"):
        batch_paths = wav_files[i:i + batch_size]
        batch_features = []

        valid_paths = []
        for fpath in batch_paths:
            try:
                waveform = load_and_preprocess(fpath)
                features = extract_mfcc_features(waveform)
                batch_features.append(features)
                valid_paths.append(fpath)
            except Exception as e:
                logger.warning(f"Skipping {fpath}: {e}")

        if not batch_features:
            continue

        # Pad to max T
        max_t = max(f.shape[-1] for f in batch_features)
        padded = []
        for feat in batch_features:
            t = feat.shape[-1]
            if t < max_t:
                pad = torch.zeros((feat.shape[0], feat.shape[1], max_t - t), dtype=feat.dtype)
                feat = torch.cat([feat, pad], dim=-1)
            padded.append(feat)

        batch_tensor = torch.stack(padded, dim=0).to(device)

        with torch.no_grad():
            embeddings = encoder(batch_tensor)  # (B, 128)
            all_embeddings.append(embeddings.cpu().numpy())
            file_order.extend(valid_paths)

    embeddings_array = np.concatenate(all_embeddings, axis=0)  # (N, 128)

    # --- Save ---
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    np.save(output_path, embeddings_array)

    # Also save file order
    order_path = output_path.replace(".npy", "_filenames.txt")
    with open(order_path, "w") as f:
        for fp in file_order:
            f.write(f"{os.path.basename(fp)}\n")

    logger.info(f"Saved {embeddings_array.shape} embeddings to {output_path}")
    logger.info(f"Saved file order to {order_path}")

    print(f"\nEmbeddings extracted: {embeddings_array.shape}")
    print(f"  Shape: {embeddings_array.shape}")
    print(f"  Saved: {output_path}")

    return embeddings_array


def main():
    parser = argparse.ArgumentParser(
        description="Audio Scam Detection — Embedding Extraction"
    )
    parser.add_argument(
        "input_folder",
        type=str,
        help="Path to folder containing WAV files.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output .npy file path (default: outputs/audio_embeddings.npy).",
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

    extract_embeddings(args.input_folder, args.output, args.checkpoint, args.batch_size)


if __name__ == "__main__":
    main()
