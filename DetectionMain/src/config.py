"""
Configuration module for the scam call text classification system.

Centralizes all hyperparameters, paths, and model settings.
"""

import os
from pathlib import Path


class Config:
    """Central configuration for the scam detection pipeline."""

    # ── Project Paths ──────────────────────────────────────────────────────
    # Use D: drive exclusively — C: drive is full.
    PROJECT_ROOT: Path = Path("D:/ScamDetectProj/DetectionMain")
    TEMP_DIR: Path = Path("D:/Temp/scam_detection")

    # Data directories
    TRANSCRIPT_DIR: Path = PROJECT_ROOT / "Transcript"
    LEGITIMATE_DIR: Path = TRANSCRIPT_DIR / "legitimate"
    SCAM_DIR: Path = TRANSCRIPT_DIR / "scam"

    # Output directories
    CHECKPOINT_DIR: Path = PROJECT_ROOT / "checkpoints"
    BEST_MODEL_DIR: Path = CHECKPOINT_DIR / "best_model"
    OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"

    # ── Dataset ────────────────────────────────────────────────────────────
    TRAIN_CSV: Path = PROJECT_ROOT / "train.csv"
    VAL_CSV: Path = PROJECT_ROOT / "val.csv"
    TEST_CSV: Path = PROJECT_ROOT / "test.csv"

    TRAIN_SPLIT: float = 0.8
    VAL_SPLIT: float = 0.1
    TEST_SPLIT: float = 0.1
    RANDOM_SEED: int = 42

    # ── Model ──────────────────────────────────────────────────────────────
    MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDING_DIM: int = 384  # MiniLM hidden size
    NUM_LABELS: int = 2
    DROPOUT_RATE: float = 0.2

    # Max sequence length — will be updated by token analysis in train.py
    MAX_LENGTH: int = 256

    # Label mapping
    LABEL_MAP: dict = {"legitimate": 0, "scam": 1}
    ID2LABEL: dict = {0: "LEGITIMATE", 1: "SCAM"}

    # ── Training ───────────────────────────────────────────────────────────
    LEARNING_RATE: float = 2e-5
    WEIGHT_DECAY: float = 0.01
    WARMUP_RATIO: float = 0.1
    NUM_EPOCHS: int = 10
    BATCH_SIZE: int = 16
    GRADIENT_ACCUMULATION_STEPS: int = 1  # auto-adjusted if needed
    MAX_GRAD_NORM: float = 1.0

    # ── Early Stopping ────────────────────────────────────────────────────
    EARLY_STOPPING_PATIENCE: int = 3
    EARLY_STOPPING_METRIC: str = "f1"  # monitor validation F1

    # ── Mixed Precision ────────────────────────────────────────────────────
    # Auto-detected: BF16 > FP16 > FP32
    USE_MIXED_PRECISION: bool = True

    # ── Export ─────────────────────────────────────────────────────────────
    ONNX_PATH: Path = OUTPUTS_DIR / "scam_detector.onnx"
    TORCHSCRIPT_PATH: Path = OUTPUTS_DIR / "scam_detector.pt"

    # ── HF API ─────────────────────────────────────────────────────────────
    HF_API_KEY: str = ""  # Set via environment variable HF_TOKEN or edit here

    # ── Ensure directories exist ───────────────────────────────────────────
    @classmethod
    def ensure_dirs(cls) -> None:
        """Create all required directories if they don't exist."""
        for d in [cls.CHECKPOINT_DIR, cls.BEST_MODEL_DIR, cls.OUTPUTS_DIR, cls.TEMP_DIR]:
            d.mkdir(parents=True, exist_ok=True)

    @classmethod
    def to_dict(cls) -> dict:
        """Return config as a serializable dict for logging / saving."""
        result = {}
        for k, v in cls.__dict__.items():
            if k.startswith("_") or callable(v):
                continue
            if isinstance(v, classmethod):
                continue
            result[k] = str(v) if isinstance(v, Path) else v
        return result
