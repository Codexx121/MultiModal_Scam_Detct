"""
Single-file audio inference for scam detection.

Usage:
    python audio_inference.py path/to/file.wav

Output:
    SCAM probability
    LEGITIMATE probability
    Prediction label
"""

import os
import sys
import logging
import argparse

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import path_cfg
from data.preprocessing import load_and_preprocess
from data.features import extract_mfcc_features
from training.train import load_checkpoint
from training.utils import detect_device

logger = logging.getLogger(__name__)


def run_inference(filepath: str, checkpoint_dir: str = None):
    """
    Run inference on a single WAV file.

    Args:
        filepath: Path to the WAV file.
        checkpoint_dir: Directory with best_model.pt (defaults to config path).

    Returns:
        Tuple of (scam_prob, legit_prob, prediction_label).
    """
    if checkpoint_dir is None:
        checkpoint_dir = path_cfg.best_model_dir

    if not os.path.exists(filepath):
        logger.error(f"File not found: {filepath}")
        sys.exit(1)

    if not os.path.exists(os.path.join(checkpoint_dir, "best_model.pt")):
        logger.error(f"Model checkpoint not found in {checkpoint_dir}")
        sys.exit(1)

    # --- Device ---
    device = detect_device()

    # --- Load model ---
    logger.info("Loading model...")
    model, info = load_checkpoint(checkpoint_dir, device)
    model.eval()

    # --- Preprocess ---
    logger.info(f"Processing: {filepath}")
    waveform = load_and_preprocess(filepath)
    features = extract_mfcc_features(waveform)  # (3, 40, T)

    # Add batch dimension
    features = features.unsqueeze(0).to(device)  # (1, 3, 40, T)

    # --- Inference ---
    with torch.no_grad():
        logits = model(features)
        probs = F.softmax(logits, dim=1).squeeze().cpu().numpy()

    scam_prob = float(probs[1])
    legit_prob = float(probs[0])
    prediction = "SCAM" if scam_prob >= 0.5 else "LEGITIMATE"

    # --- Output ---
    print("\n" + "=" * 40)
    print(f"  File:       {os.path.basename(filepath)}")
    print(f"  SCAM:       {scam_prob:.4f}")
    print(f"  LEGITIMATE: {legit_prob:.4f}")
    print(f"  Prediction: {prediction}")
    print("=" * 40 + "\n")

    return scam_prob, legit_prob, prediction


def main():
    parser = argparse.ArgumentParser(
        description="Audio Scam Detection — Single File Inference"
    )
    parser.add_argument(
        "filepath",
        type=str,
        help="Path to the WAV file to classify.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint directory (default: checkpoints/audio_best_model).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    run_inference(args.filepath, args.checkpoint)


if __name__ == "__main__":
    main()
