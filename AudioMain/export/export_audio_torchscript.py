"""
Export the trained AudioEncoder to TorchScript format for optimized PyTorch inference.

Usage:
    python export_audio_torchscript.py

Generates:
    outputs/audio_encoder.pt

The exported TorchScript model can be loaded without the original Python class definition.
"""

import os
import sys
import logging
import argparse

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import path_cfg, audio_cfg
from models.audio_encoder import AudioEncoder
from training.train import load_checkpoint
from training.utils import detect_device

logger = logging.getLogger(__name__)


def export_to_torchscript(
    checkpoint_dir: str = None,
    output_path: str = None,
    method: str = "trace",
):
    """
    Export the AudioEncoder to TorchScript format.

    Args:
        checkpoint_dir: Directory with best_model.pt.
        output_path: Output .pt file path.
        method: 'trace' (default) or 'script'.
    """
    if checkpoint_dir is None:
        checkpoint_dir = path_cfg.best_model_dir
    if output_path is None:
        output_path = path_cfg.torchscript_path

    # --- Load model ---
    device = detect_device()
    logger.info("Loading model for TorchScript export...")
    model, info = load_checkpoint(checkpoint_dir, device)
    encoder = model.encoder
    encoder.eval()
    encoder.cpu()

    # --- Dummy input ---
    dummy_input = torch.randn(1, 3, audio_cfg.n_mfcc, 200, dtype=torch.float32)

    # --- Export ---
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    if method == "trace":
        traced_model = torch.jit.trace(encoder, dummy_input)
    else:
        traced_model = torch.jit.script(encoder)

    traced_model.save(output_path)
    logger.info(f"TorchScript model saved to {output_path}")

    # --- Verify ---
    loaded = torch.jit.load(output_path)
    loaded.eval()

    with torch.no_grad():
        original_output = encoder(dummy_input)
        loaded_output = loaded(dummy_input)

    diff = (original_output - loaded_output).abs().max().item()
    logger.info(f"Original vs TorchScript max difference: {diff:.6f}")

    if diff < 1e-5:
        logger.info("TorchScript verification: PASSED")
    else:
        logger.warning(f"TorchScript output differs (max diff = {diff:.6f})")

    # Test with different input length (variable time)
    dummy_input2 = torch.randn(4, 3, audio_cfg.n_mfcc, 150, dtype=torch.float32)
    with torch.no_grad():
        out2 = loaded(dummy_input2)
    logger.info(f"Batch inference test: input {dummy_input2.shape} → output {out2.shape}")

    print(f"\nTorchScript export complete: {output_path}")

    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Export AudioEncoder to TorchScript format."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint directory.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output .pt path.",
    )
    parser.add_argument(
        "--method",
        type=str,
        choices=["trace", "script"],
        default="trace",
        help="Export method: trace (default) or script.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    export_to_torchscript(args.checkpoint, args.output, args.method)


if __name__ == "__main__":
    main()
