#!/usr/bin/env python
"""
MultiModal Scam Call Detection Runtime — CLI Entry Point.

Usage:
    python main.py --audio sample.wav
    python main.py --audio live_call.wav --threshold 0.8
    python main.py --audio call.wav --window 5.0 --overlap 0.5

All models are loaded from existing checkpoints. No training occurs.
"""

import os
import sys
print("Initializing MultiModal Scam Detection...", flush=True)
import argparse
import logging
from pathlib import Path

# ── Ensure D: drive environment ─────────────────────────────────────────
os.environ.setdefault("HF_HOME", "D:/Temp/huggingface_cache")
os.environ.setdefault("TORCH_HOME", "D:/Temp/torch_cache")
os.environ.setdefault("TMP", "D:/Temp")
os.environ.setdefault("TEMP", "D:/Temp")
os.makedirs("D:/Temp", exist_ok=True)

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import cfg
from model_loader import load_all_models
from stream_detector import ScamStreamDetector, print_summary


def setup_logging(verbose: bool = False) -> None:
    """Configure logging based on verbosity."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="MultiModal Scam Call Detection — Real-time Sliding Window Inference",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --audio call_sample.wav
  python main.py --audio suspicious.wav --threshold 0.80
  python main.py --audio long_call.wav --window 3.0 --overlap 0.67

The system uses:
  - Vosk ASR for speech-to-text (vosk-model-small-en-us-0.15)
  - Fine-tuned MiniLM for text embeddings (384-D)
  - Trained AudioEncoder for audio embeddings (128-D)
  - Trained FusionMLP for multimodal scam classification
        """,
    )

    parser.add_argument(
        "--audio",
        type=str,
        required=True,
        help="Path to input WAV file.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=cfg.RISK_THRESHOLD,
        help=f"Alert threshold for running risk score (default: {cfg.RISK_THRESHOLD}).",
    )
    parser.add_argument(
        "--window",
        type=float,
        default=cfg.WINDOW_DURATION_SEC,
        help=f"Sliding window duration in seconds (default: {cfg.WINDOW_DURATION_SEC}).",
    )
    parser.add_argument(
        "--overlap",
        type=float,
        default=cfg.WINDOW_OVERLAP,
        help=f"Window overlap fraction 0.0-1.0 (default: {cfg.WINDOW_OVERLAP}).",
    )
    parser.add_argument(
        "--risk-window",
        type=int,
        default=cfg.RISK_WINDOW_SIZE,
        help=f"Number of windows for rolling risk average (default: {cfg.RISK_WINDOW_SIZE}).",
    )
    parser.add_argument(
        "--batch",
        action="store_true",
        help="Use batch processing mode (slightly faster, same output).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug-level logging.",
    )

    return parser.parse_args()


def main() -> None:
    """Main entry point."""
    args = parse_args()
    setup_logging(args.verbose)

    logger = logging.getLogger(__name__)

    print("\n" + "═" * 55)
    print("  MULTIMODAL SCAM DETECTION RUNTIME")
    print("═" * 55)

    # ── Validate input ──────────────────────────────────────────────────
    wav_path = args.audio
    if not os.path.exists(wav_path):
        print(f"\n[ERROR] Audio file not found: {wav_path}")
        sys.exit(1)
    if not wav_path.lower().endswith(".wav"):
        print(f"\n[ERROR] Only .WAV files are supported. Got: {wav_path}")
        sys.exit(1)

    # ── Validate checkpoints ────────────────────────────────────────────
    print("\n[1/4] Validating checkpoints...")
    if not cfg.validate_checkpoints():
        sys.exit(1)
    print("  ✓ All checkpoints found.")

    # ── Load all models ─────────────────────────────────────────────────
    print("\n[2/4] Loading models (one-time initialization)...")
    try:
        text_model, tokenizer, audio_encoder, fusion_model, device = load_all_models()
    except Exception as e:
        print(f"\n[ERROR] Failed to load models: {e}")
        sys.exit(1)

    print(f"  ✓ MiniLM:      loaded on {device}")
    print(f"  ✓ AudioEncoder: loaded on {device}")
    print(f"  ✓ FusionMLP:    loaded on {device}")

    # ── Initialize detector ─────────────────────────────────────────────
    print("\n[3/4] Initializing stream detector...")
    detector = ScamStreamDetector(
        text_model=text_model,
        tokenizer=tokenizer,
        audio_encoder=audio_encoder,
        fusion_model=fusion_model,
        device=device,
        window_sec=args.window,
        overlap=args.overlap,
        risk_window_size=args.risk_window,
        risk_threshold=args.threshold,
    )
    print(f"  ✓ Window: {args.window}s, Overlap: {args.overlap:.0%}")
    print(f"  ✓ Risk window: {args.risk_window}, Threshold: {args.threshold}")

    # ── Process audio ───────────────────────────────────────────────────
    print(f"\n[4/4] Processing audio file...")
    print(f"  File: {wav_path}")

    if args.batch:
        results = detector.process_file_batch(wav_path)
    else:
        results = detector.process_file(wav_path)

    # ── Print summary ───────────────────────────────────────────────────
    print_summary(results, args.threshold)


if __name__ == "__main__":
    main()
