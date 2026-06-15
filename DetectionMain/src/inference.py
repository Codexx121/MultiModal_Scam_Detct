"""
Single-file inference script for scam call classification.

Usage:
    python src/inference.py path/to/transcript.txt

Output:
    SCAM:       0.91
    LEGITIMATE: 0.09
    Prediction: SCAM
"""

import logging
import sys
from pathlib import Path

import torch

from src.config import Config
from src.model import ScamClassifier, load_pretrained_tokenizer

logger = logging.getLogger(__name__)


def load_model_and_tokenizer(
    model_dir: Path = Config.BEST_MODEL_DIR,
    device: torch.device = None,
):
    """
    Load the trained ScamClassifier and its tokenizer from a checkpoint directory.

    Args:
        model_dir: Path to the saved model directory.
        device: Torch device to load the model onto.

    Returns:
        (model, tokenizer, device)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger.info(f"Loading model from {model_dir}")
    logger.info(f"Using device: {device}")

    # Load tokenizer
    tokenizer = load_pretrained_tokenizer(str(model_dir))

    # Load model
    model = ScamClassifier()
    state_dict_path = model_dir / "pytorch_model.bin"
    if not state_dict_path.exists():
        # Try safetensors
        state_dict_path = model_dir / "model.safetensors"
    if not state_dict_path.exists():
        raise FileNotFoundError(
            f"No model weights found in {model_dir}. "
            "Expected pytorch_model.bin or model.safetensors."
        )

    from safetensors.torch import load_file
    if state_dict_path.suffix == ".safetensors":
        state_dict = load_file(str(state_dict_path))
    else:
        state_dict = torch.load(state_dict_path, map_location="cpu", weights_only=True)

    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()

    logger.info(f"Model loaded successfully from {model_dir}")
    return model, tokenizer, device


def predict_transcript(
    text: str,
    model: ScamClassifier,
    tokenizer,
    device: torch.device,
    max_length: int = None,
) -> dict:
    """
    Run inference on a single transcript text.

    Args:
        text: The transcript text to classify.
        model: The trained ScamClassifier.
        tokenizer: The MiniLM tokenizer.
        device: Torch device.
        max_length: Max sequence length. Uses Config.MAX_LENGTH if None.

    Returns:
        Dict with 'scam_probability', 'legitimate_probability', 'prediction'.
    """
    if max_length is None:
        max_length = Config.MAX_LENGTH

    # Tokenize
    encoding = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors="pt",
    )

    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    # Predict
    with torch.no_grad():
        probs = model.predict_proba(input_ids, attention_mask)

    prob_legitimate = float(probs[0, 0].cpu())
    prob_scam = float(probs[0, 1].cpu())
    pred_idx = int(torch.argmax(probs[0]).cpu())
    prediction = Config.ID2LABEL[pred_idx]

    return {
        "scam_probability": prob_scam,
        "legitimate_probability": prob_legitimate,
        "prediction": prediction,
    }


def main():
    """Command-line entry point."""
    if len(sys.argv) < 2:
        print("Usage: python src/inference.py path/to/transcript.txt")
        sys.exit(1)

    file_path = Path(sys.argv[1])
    if not file_path.exists():
        print(f"Error: File not found: {file_path}")
        sys.exit(1)

    # Setup logging
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    # Read transcript
    text = file_path.read_text(encoding="utf-8", errors="replace")

    # Load model
    model, tokenizer, device = load_model_and_tokenizer()

    # Predict
    result = predict_transcript(text, model, tokenizer, device)

    # Print results
    print(f"\nSCAM:       {result['scam_probability']:.4f}")
    print(f"LEGITIMATE: {result['legitimate_probability']:.4f}")
    print(f"Prediction: {result['prediction']}")


if __name__ == "__main__":
    main()
