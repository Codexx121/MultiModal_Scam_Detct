"""
ONNX export script.

Exports the trained ScamClassifier to ONNX format for production deployment.

Usage:
    python src/export_onnx.py

Generates:
    outputs/scam_detector.onnx
"""

import logging
from pathlib import Path

import torch

from src.config import Config
from src.inference import load_model_and_tokenizer

logger = logging.getLogger(__name__)


def export_to_onnx(
    model: torch.nn.Module,
    tokenizer,
    output_path: Path = Config.ONNX_PATH,
    max_length: int = None,
) -> Path:
    """
    Export the trained ScamClassifier to ONNX format.

    The exported model accepts:
      - input_ids:      int64 tensor [batch, seq_len]
      - attention_mask: int64 tensor [batch, seq_len]

    And returns:
      - logits: float32 tensor [batch, 2]

    Args:
        model: Trained ScamClassifier.
        tokenizer: MiniLM tokenizer (used for dummy input creation).
        output_path: Path for the .onnx file.
        max_length: Max sequence length. Uses Config.MAX_LENGTH if None.

    Returns:
        Path to the exported .onnx file.
    """
    if max_length is None:
        max_length = Config.MAX_LENGTH

    model.eval()
    device = next(model.parameters()).device

    logger.info(f"Exporting model to ONNX: {output_path}")
    logger.info(f"  Model device: {device}")
    logger.info(f"  Max length:   {max_length}")

    # Create dummy input for tracing
    dummy_input_ids = torch.randint(0, 30522, (1, max_length), dtype=torch.long).to(device)
    dummy_attention_mask = torch.ones((1, max_length), dtype=torch.long).to(device)

    # Export
    torch.onnx.export(
        model,
        ({"input_ids": dummy_input_ids, "attention_mask": dummy_attention_mask},),
        str(output_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size"},
            "attention_mask": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
        opset_version=17,
        do_constant_folding=True,
    )

    logger.info(f"ONNX model exported to {output_path}")
    return output_path


def verify_onnx(model_path: Path, max_length: int = None) -> None:
    """
    Verify the exported ONNX model can run inference.

    Args:
        model_path: Path to the .onnx file.
        max_length: Max sequence length.
    """
    if max_length is None:
        max_length = Config.MAX_LENGTH

    try:
        import onnxruntime as ort

        logger.info("Verifying ONNX model...")

        # Determine provider
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] \
            if torch.cuda.is_available() else ["CPUExecutionProvider"]

        session = ort.InferenceSession(str(model_path), providers=providers)

        # Create test input
        import numpy as np
        dummy_input_ids = np.random.randint(0, 30522, (2, max_length)).astype(np.int64)
        dummy_mask = np.ones((2, max_length), dtype=np.int64)

        # Run inference
        outputs = session.run(
            ["logits"],
            {"input_ids": dummy_input_ids, "attention_mask": dummy_mask},
        )

        logger.info(f"  ONNX inference successful!")
        logger.info(f"  Output logits shape: {outputs[0].shape}")
        logger.info(f"  Sample logits:\n{outputs[0]}")

    except ImportError:
        logger.warning("onnxruntime not installed. Skipping verification.")
    except Exception as e:
        logger.error(f"ONNX verification failed: {e}")
        raise


def main():
    """Entry point for ONNX export."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    Config.ensure_dirs()

    model, tokenizer, device = load_model_and_tokenizer()

    onnx_path = export_to_onnx(model, tokenizer)
    verify_onnx(onnx_path)

    logger.info("ONNX export complete.")


if __name__ == "__main__":
    main()
