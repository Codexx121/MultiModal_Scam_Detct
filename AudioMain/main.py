"""
Main entry point for the Audio Scam Detection system.

Usage:
    python main.py                 → Run full training pipeline
    python main.py --infer FILE    → Run single-file inference
    python main.py --batch FOLDER  → Run batch inference
    python main.py --extract FOLDER → Extract embeddings
    python main.py --export-onnx   → Export to ONNX
    python main.py --export-ts     → Export to TorchScript

This script orchestrates the entire project workflow.
"""

import os
import sys
import argparse
import logging

# Ensure the project root is importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def setup_logging():
    """Configure global logging."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def cmd_train():
    """Run the full training pipeline."""
    from training.train import run_training
    run_training()


def cmd_infer(filepath: str, checkpoint: str = None):
    """Run single-file inference."""
    from inference.audio_inference import run_inference
    run_inference(filepath, checkpoint)


def cmd_batch(folder: str, output: str = "predictions.csv", checkpoint: str = None, batch_size: int = 16):
    """Run batch inference."""
    from inference.batch_audio_inference import run_batch_inference
    run_batch_inference(folder, output, checkpoint, batch_size)


def cmd_extract(folder: str, output: str = None, checkpoint: str = None, batch_size: int = 16):
    """Extract 128-D audio embeddings."""
    from inference.extract_audio_embeddings import extract_embeddings
    extract_embeddings(folder, output, checkpoint, batch_size)


def cmd_export_onnx(checkpoint: str = None, output: str = None):
    """Export encoder to ONNX."""
    from export.export_audio_onnx import export_to_onnx
    export_to_onnx(checkpoint, output)


def cmd_export_ts(checkpoint: str = None, output: str = None, method: str = "trace"):
    """Export encoder to TorchScript."""
    from export.export_audio_torchscript import export_to_torchscript
    export_to_torchscript(checkpoint, output, method)


def main():
    parser = argparse.ArgumentParser(
        description="Audio Scam Detection System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                              Train the model
  python main.py --infer call.wav             Classify a single file
  python main.py --batch ./test_calls         Batch classify a folder
  python main.py --extract ./calls            Extract 128-D embeddings
  python main.py --export-onnx               Export to ONNX
  python main.py --export-ts                 Export to TorchScript
        """,
    )

    parser.add_argument(
        "--infer",
        type=str,
        metavar="FILE",
        help="Run inference on a single WAV file.",
    )
    parser.add_argument(
        "--batch",
        type=str,
        metavar="FOLDER",
        help="Run batch inference on a folder of WAV files.",
    )
    parser.add_argument(
        "--extract",
        type=str,
        metavar="FOLDER",
        help="Extract 128-D audio embeddings from a folder.",
    )
    parser.add_argument(
        "--export-onnx",
        action="store_true",
        help="Export AudioEncoder to ONNX format.",
    )
    parser.add_argument(
        "--export-ts",
        action="store_true",
        help="Export AudioEncoder to TorchScript format.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output path for batch inference or embeddings.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint directory.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size for inference/embedding extraction.",
    )

    args = parser.parse_args()
    setup_logging()

    # Determine which mode to run
    if args.infer:
        cmd_infer(args.infer, args.checkpoint)
    elif args.batch:
        cmd_batch(args.batch, args.output or "predictions.csv", args.checkpoint, args.batch_size)
    elif args.extract:
        cmd_extract(args.extract, args.output, args.checkpoint, args.batch_size)
    elif args.export_onnx:
        cmd_export_onnx(args.checkpoint, args.output)
    elif args.export_ts:
        cmd_export_ts(args.checkpoint, args.output)
    else:
        # Default: run training
        cmd_train()


if __name__ == "__main__":
    main()
