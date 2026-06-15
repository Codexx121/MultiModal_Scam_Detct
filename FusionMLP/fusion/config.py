"""
FusionMLP configuration — centralized paths, hyperparameters, and constants.

Uses the EdgeCallSynth dataset (paired WAV + transcript files with matching names)
and the pre-trained MiniLM (DetectionMain) + AudioEncoder (AudioMain) as frozen
feature extractors.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class FusionConfig:
    """Central configuration for the FusionMLP training pipeline."""

    # ── Project Root ───────────────────────────────────────────────────
    PROJECT_ROOT: Path = Path("D:/ScamDetectProj/FusionMLP")

    # ── Output Directories (resolved in __post_init__) ─────────────────
    CHECKPOINT_DIR: Path = field(default=None)
    OUTPUTS_DIR: Path = field(default=None)

    # ── Dataset ────────────────────────────────────────────────────────
    # EdgeCallSynth dataset: paired WAV + transcript files with matching names.
    DATASET_AUDIO_DIR: Path = Path(
        "D:/ScamDetectProj/DialogueGen/ScamCallSynth/Main/EdgeCallSynth/dataset_output/audio"
    )
    DATASET_TRANSCRIPT_DIR: Path = Path(
        "D:/ScamDetectProj/DialogueGen/ScamCallSynth/Main/EdgeCallSynth/dataset_output/transcripts"
    )
    METADATA_CSV: Path = Path(
        "D:/ScamDetectProj/DialogueGen/ScamCallSynth/Main/EdgeCallSynth/dataset_output/metadata/metadata.csv"
    )

    # ── Saved NPZ files (resolved in __post_init__) ────────────────────
    TRAIN_NPZ: Path = field(default=None)
    VAL_NPZ: Path = field(default=None)
    TEST_NPZ: Path = field(default=None)

    # ── Existing Models ────────────────────────────────────────────────
    MINILM_CHECKPOINT_DIR: Path = Path(
        "D:/ScamDetectProj/DetectionMain/checkpoints/best_model"
    )
    AUDIO_CHECKPOINT_DIR: Path = Path(
        "D:/ScamDetectProj/AudioMain/checkpoints/audio_best_model"
    )

    # ── Embedding Dimensions ───────────────────────────────────────────
    TEXT_EMBEDDING_DIM: int = 384   # MiniLM output
    AUDIO_EMBEDDING_DIM: int = 128  # AudioEncoder output
    FUSION_EMBEDDING_DIM: int = 512  # 384 + 128

    # ── FusionMLP Architecture ─────────────────────────────────────────
    HIDDEN_DIM_1: int = 256
    HIDDEN_DIM_2: int = 64
    DROPOUT_1: float = 0.3
    DROPOUT_2: float = 0.2
    NUM_CLASSES: int = 2

    # ── Label Mapping ──────────────────────────────────────────────────
    LABEL_STR2ID: dict = field(default_factory=lambda: {"legitimate": 0, "scam": 1})
    LABEL_ID2STR: dict = field(default_factory=lambda: {0: "LEGITIMATE", 1: "SCAM"})

    # ── Dataset Split ──────────────────────────────────────────────────
    TRAIN_SPLIT: float = 0.80
    VAL_SPLIT: float = 0.10   # test is remainder (0.10)
    RANDOM_SEED: int = 42

    # ── Text Tokenization ──────────────────────────────────────────────
    MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
    MAX_LENGTH: int = 256

    # ── Audio Feature Extraction ───────────────────────────────────────
    AUDIO_TARGET_SR: int = 22050
    AUDIO_N_MFCC: int = 40
    AUDIO_N_FFT: int = 2048
    AUDIO_HOP_LENGTH: int = 512
    AUDIO_N_MELS: int = 128

    # ── Training ───────────────────────────────────────────────────────
    LEARNING_RATE: float = 1e-3
    WEIGHT_DECAY: float = 1e-4
    BATCH_SIZE: int = 64
    NUM_EPOCHS: int = 50
    EARLY_STOPPING_PATIENCE: int = 5
    EARLY_STOPPING_METRIC: str = "f1"

    # ── Checkpoint ─────────────────────────────────────────────────────
    BEST_MODEL_PATH: Path = field(default=None)

    # ── Mixed Precision ────────────────────────────────────────────────
    USE_AMP: bool = True

    # ── Drive / Env ────────────────────────────────────────────────────
    TEMP_DIR: Path = Path("D:/Temp/fusionmlp")

    def __post_init__(self):
        """Resolve derived paths."""
        if self.CHECKPOINT_DIR is None:
            self.CHECKPOINT_DIR = self.PROJECT_ROOT / "checkpoints"
        if self.OUTPUTS_DIR is None:
            self.OUTPUTS_DIR = self.PROJECT_ROOT / "outputs"
        if self.TRAIN_NPZ is None:
            self.TRAIN_NPZ = self.OUTPUTS_DIR / "train_fusion.npz"
        if self.VAL_NPZ is None:
            self.VAL_NPZ = self.OUTPUTS_DIR / "val_fusion.npz"
        if self.TEST_NPZ is None:
            self.TEST_NPZ = self.OUTPUTS_DIR / "test_fusion.npz"
        if self.BEST_MODEL_PATH is None:
            self.BEST_MODEL_PATH = self.CHECKPOINT_DIR / "fusion_best_model.pt"

    def ensure_dirs(self) -> None:
        """Create all required directories."""
        for d in [self.CHECKPOINT_DIR, self.OUTPUTS_DIR, self.TEMP_DIR]:
            d.mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> dict:
        """Serializable dict for logging."""
        result = {}
        for k, v in self.__dict__.items():
            if k.startswith("_") or callable(v):
                continue
            result[k] = str(v) if isinstance(v, Path) else v
        return result


# Singleton instance
cfg = FusionConfig()

