"""
TorchScript export script.

Exports the trained ScamClassifier to TorchScript format for deployment
in environments without Python (C++ production, mobile, etc.).

Usage:
    python src/export_torchscript.py

Generates:
    outputs/scam_detector.pt
"""

import logging
from pathlib import Path

import torch

from src.config import Config
from src.inference import load_model_and_tokenizer
from src.model import ScamClassifier

logger = logging.getLogger(__name__)


class ScamClassifierScriptable(torch.nn.Module):
    """
    TorchScript-compatible wrapper around ScamClassifier.

    This wrapper provides a single forward method that accepts
    input_ids and attention_mask, and returns logits.
    """

    def __init__(self, model: ScamClassifier) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass returning classification logits.

        Args:
            input_ids: Token indices [batch, seq_len].
            attention_mask: Attention mask [batch, seq_len].

        Returns:
            Logits tensor [batch, 2].
        """
        return self.model.forward(input_ids, attention_mask)["logits"]


def export_to_torchscript(
    model: ScamClassifier,
    output_path: Path = Config.TORCHSCRIPT_PATH,
    max_length: int = None,
) -> Path:
    """
    Export the trained ScamClassifier to TorchScript (scripted).

    The exported module accepts:
      - input_ids:      int64 tensor [batch, seq_len]
      - attention_mask: int64 tensor [batch, seq_len]

    And returns:
      - logits: float32 tensor [batch, 2]

    Args:
        model: Trained ScamClassifier.
        output_path: Path for the .pt file.
        max_length: Max sequence length for dummy input.

    Returns:
        Path to the exported .pt file.
    """
    if max_length is None:
        max_length = Config.MAX_LENGTH

    model.eval()
    device = next(model.parameters()).device

    logger.info(f"Exporting model to TorchScript: {output_path}")
    logger.info(f"  Model device: {device}")
    logger.info(f"  Max length:   {max_length}")

    # Wrap in scriptable module
    scriptable_model = ScamClassifierScriptable(model)
    scriptable_model.eval()

    # Create dummy input for tracing
    dummy_input_ids = torch.randint(0, 30522, (1, max_length), dtype=torch.long).to(device)
    dummy_attention_mask = torch.ones((1, max_length), dtype=torch.long).to(device)

    # Use tracing to create TorchScript
    try:
        traced_model = torch.jit.trace(
            scriptable_model,
            (dummy_input_ids, dummy_attention_mask),
            strict=False,
        )
        traced_model.save(str(output_path))
        logger.info(f"TorchScript model exported to {output_path}")
    except Exception as e:
        logger.error(f"TorchScript tracing failed: {e}")
        # Fallback to scripting
        logger.info("Falling back to torch.jit.script...")
        try:
            scripted_model = torch.jit.script(scriptable_model)
            scripted_model.save(str(output_path))
            logger.info(f"TorchScript model exported (scripted) to {output_path}")
        except Exception as e2:
            logger.error(f"TorchScript scripting also failed: {e2}")
            raise

    return output_path


def verify_torchscript(model_path: Path, max_length: int = None) -> None:
    """
    Verify the exported TorchScript model can run inference.

    Args:
        model_path: Path to the .pt file.
        max_length: Max sequence length.
    """
    if max_length is None:
        max_length = Config.MAX_LENGTH

    logger.info("Verifying TorchScript model...")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load the TorchScript model
    loaded_model = torch.jit.load(str(model_path), map_location=device)
    loaded_model.eval()

    # Create test input
    dummy_input_ids = torch.randint(0, 30522, (2, max_length), dtype=torch.long).to(device)
    dummy_mask = torch.ones((2, max_length), dtype=torch.long).to(device)

    # Run inference
    with torch.no_grad():
        logits = loaded_model(dummy_input_ids, dummy_mask)

    logger.info(f"  TorchScript inference successful!")
    logger.info(f"  Output logits shape: {logits.shape}")
    logger.info(f"  Sample logits:\n{logits}")


def main():
    """Entry point for TorchScript export."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    Config.ensure_dirs()

    model, tokenizer, device = load_model_and_tokenizer()

    ts_path = export_to_torchscript(model)
    verify_torchscript(ts_path)

    logger.info("TorchScript export complete.")


if __name__ == "__main__":
    main()
