"""
Export the trained AudioEncoder to ONNX format for cross-platform inference.

Usage:
    python export_audio_onnx.py

Generates:
    outputs/audio_encoder.onnx

The exported ONNX model takes MFCC features as input and produces 128-D embeddings.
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


def export_to_onnx(
    checkpoint_dir: str = None,
    output_path: str = None,
    dynamic_axes: bool = True,
):
    """
    Export the AudioEncoder to ONNX format.

    Args:
        checkpoint_dir: Directory with best_model.pt.
        output_path: Output .onnx file path.
        dynamic_axes: If True, use dynamic time axis for variable-length inputs.
    """
    if checkpoint_dir is None:
        checkpoint_dir = path_cfg.best_model_dir
    if output_path is None:
        output_path = path_cfg.onnx_path

    # --- Load model ---
    device = detect_device()
    logger.info("Loading model for ONNX export...")
    model, info = load_checkpoint(checkpoint_dir, device)
    encoder = model.encoder
    encoder.eval()
    encoder.cpu()

    # --- Dummy input ---
    # Shape: (1, 3, 40, T) — T can vary
    dummy_t = 200  # representative time frames
    dummy_input = torch.randn(1, 3, audio_cfg.n_mfcc, dummy_t, dtype=torch.float32)

    # --- Export ---
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    if dynamic_axes:
        dynamic_axes_config = {
            "input": {0: "batch_size", 3: "time_frames"},
            "output": {0: "batch_size"},
        }
    else:
        dynamic_axes_config = None

    torch.onnx.export(
        encoder,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["embedding"],
        dynamic_axes=dynamic_axes_config,
    )

    logger.info(f"ONNX model exported to {output_path}")

    # --- Verify ---
    try:
        import onnx
        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)
        logger.info("ONNX model verification: PASSED")
    except ImportError:
        logger.warning("onnx package not installed — skipping verification")
    except Exception as e:
        logger.error(f"ONNX verification failed: {e}")

    # --- Test inference with ONNX Runtime ---
    try:
        import onnxruntime as ort
        ort_session = ort.InferenceSession(output_path, providers=["CPUExecutionProvider"])

        # Run with same dummy input
        ort_inputs = {"input": dummy_input.numpy()}
        ort_outputs = ort_session.run(None, ort_inputs)

        # Compare with PyTorch output
        with torch.no_grad():
            pt_output = encoder(dummy_input).numpy()

        diff = np.abs(ort_outputs[0] - pt_output).max()
        logger.info(f"ONNX vs PyTorch max difference: {diff:.6f}")
        if diff < 1e-4:
            logger.info("ONNX inference verification: PASSED")
        else:
            logger.warning(f"ONNX inference differs from PyTorch (max diff = {diff:.6f})")

    except ImportError:
        logger.warning("onnxruntime not installed — skipping inference test")
    except Exception as e:
        logger.error(f"ONNX inference test failed: {e}")

    print(f"\nONNX export complete: {output_path}")

    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Export AudioEncoder to ONNX format."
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
        help="Output .onnx path.",
    )
    parser.add_argument(
        "--static-axes",
        action="store_true",
        help="Disable dynamic axes (fixed time dimension).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    export_to_onnx(args.checkpoint, args.output, dynamic_axes=not args.static_axes)


if __name__ == "__main__":
    import numpy as np
    main()
