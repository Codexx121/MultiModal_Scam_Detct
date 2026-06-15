"""
Central configuration for the MultiModal Scam Detection Runtime.

All paths use D: drive exclusively. All models are loaded from existing checkpoints.
No training, no dataset generation, no embedding regeneration.
"""

import os
from pathlib import Path
from dataclasses import dataclass, field


@dataclass
class RuntimeConfig:
    """Single source of truth for all paths, thresholds, and constants."""

    # ── Project Root ───────────────────────────────────────────────────
    PROJECT_ROOT: Path = Path("D:/ScamDetectProj/MultiModal_runner")

    # ═══════════════════════════════════════════════════════════════════
    # EXISTING CHECKPOINTS — DO NOT MODIFY
    # ═══════════════════════════════════════════════════════════════════

    # Fine-tuned MiniLM (text encoder, 384-D embeddings)
    MINILM_CHECKPOINT_DIR: Path = Path(
        "D:/ScamDetectProj/DetectionMain/checkpoints/best_model"
    )
    # HF model name for the base MiniLM (cached / downloaded as needed)
    MINILM_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Trained Audio Encoder (Conv2D, 128-D embeddings)
    AUDIO_CHECKPOINT_PATH: Path = Path(
        "D:/ScamDetectProj/AudioMain/checkpoints/audio_best_model/best_model.pt"
    )

    # Trained FusionMLP (512-D → 256 → 64 → 2)
    FUSION_CHECKPOINT_PATH: Path = Path(
        "D:/ScamDetectProj/FusionMLP/checkpoints/fusion_best_model.pt"
    )

    # ═══════════════════════════════════════════════════════════════════
    # VOSK ASR
    # ═══════════════════════════════════════════════════════════════════
    VOSK_MODEL_DIR: Path = Path("D:/ScamDetectProj/Scam/vosk-model-small-en-us-0.15")
    # Fallback: download URL if model not found
    VOSK_MODEL_URL: str = (
        "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip"
    )
    VOSK_MODEL_ZIP_SIZE_MB: int = 42  # approximate

    # ═══════════════════════════════════════════════════════════════════
    # EMBEDDING DIMENSIONS
    # ═══════════════════════════════════════════════════════════════════
    TEXT_EMBEDDING_DIM: int = 384     # MiniLM output
    AUDIO_EMBEDDING_DIM: int = 128    # AudioEncoder output
    FUSION_EMBEDDING_DIM: int = 512   # 384 + 128

    # ═══════════════════════════════════════════════════════════════════
    # FUSION MLP ARCHITECTURE (must match trained model)
    # ═══════════════════════════════════════════════════════════════════
    FUSION_HIDDEN_DIM_1: int = 256
    FUSION_HIDDEN_DIM_2: int = 64
    FUSION_DROPOUT_1: float = 0.3
    FUSION_DROPOUT_2: float = 0.2
    FUSION_NUM_CLASSES: int = 2

    # ═══════════════════════════════════════════════════════════════════
    # SLIDING WINDOW
    # ═══════════════════════════════════════════════════════════════════
    WINDOW_DURATION_SEC: float = 5.0   # seconds per window
    WINDOW_OVERLAP: float = 0.5        # 50% overlap between windows

    # ═══════════════════════════════════════════════════════════════════
    # ROLLING RISK SCORE
    # ═══════════════════════════════════════════════════════════════════
    RISK_WINDOW_SIZE: int = 6          # number of windows to average
    RISK_THRESHOLD: float = 0.75       # alert if running risk > threshold

    # ═══════════════════════════════════════════════════════════════════
    # AUDIO FEATURE EXTRACTION
    # ═══════════════════════════════════════════════════════════════════
    AUDIO_TARGET_SR: int = 22050
    AUDIO_N_MFCC: int = 40
    AUDIO_N_FFT: int = 2048
    AUDIO_HOP_LENGTH: int = 512
    AUDIO_N_MELS: int = 128

    # ═══════════════════════════════════════════════════════════════════
    # TEXT TOKENIZATION
    # ═══════════════════════════════════════════════════════════════════
    TEXT_MAX_LENGTH: int = 256

    # ═══════════════════════════════════════════════════════════════════
    # LABEL MAPPING
    # ═══════════════════════════════════════════════════════════════════
    LABEL_ID2STR: dict = field(default_factory=lambda: {0: "LEGITIMATE", 1: "SCAM"})

    # ═══════════════════════════════════════════════════════════════════
    # DRIVE / ENV
    # ═══════════════════════════════════════════════════════════════════
    TEMP_DIR: Path = Path("D:/Temp/multimodal_runner")

    def __post_init__(self) -> None:
        """Ensure D: drive env vars and create temp directory."""
        os.environ.setdefault("HF_HOME", "D:/Temp/huggingface_cache")
        os.environ.setdefault("TORCH_HOME", "D:/Temp/torch_cache")
        os.environ.setdefault("TMP", "D:/Temp")
        os.environ.setdefault("TEMP", "D:/Temp")
        os.makedirs("D:/Temp", exist_ok=True)
        self.TEMP_DIR.mkdir(parents=True, exist_ok=True)

    def validate_checkpoints(self) -> bool:
        """Check that all required checkpoints exist. Returns True if all present."""
        missing = []
        if not self.MINILM_CHECKPOINT_DIR.exists():
            missing.append(f"MiniLM checkpoint dir: {self.MINILM_CHECKPOINT_DIR}")
        elif not (self.MINILM_CHECKPOINT_DIR / "model.safetensors").exists():
            missing.append(
                f"model.safetensors in {self.MINILM_CHECKPOINT_DIR}"
            )
        if not self.AUDIO_CHECKPOINT_PATH.exists():
            missing.append(f"Audio checkpoint: {self.AUDIO_CHECKPOINT_PATH}")
        if not self.FUSION_CHECKPOINT_PATH.exists():
            missing.append(f"Fusion checkpoint: {self.FUSION_CHECKPOINT_PATH}")

        if missing:
            print("[ERROR] Missing checkpoints:")
            for m in missing:
                print(f"  - {m}")
            return False
        return True


# Singleton instance
cfg = RuntimeConfig()
