"""
Global configuration for the Audio Scam Detection system.

All paths, hyperparameters, and feature extraction settings are centralized here.
"""

import os
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class AudioConfig:
    """Central configuration for audio preprocessing and feature extraction."""

    # --- Audio Preprocessing ---
    target_sr: int = 22050           # Typical sample rate of WAV files (detected per-file)
    mono: bool = True               # Convert to mono channel
    normalize: bool = True          # Amplitude normalization

    # --- MFCC Feature Extraction ---
    n_mfcc: int = 40                # Number of MFCC coefficients
    n_fft: int = 2048               # FFT window size
    hop_length: int = 512           # Hop length between frames
    n_mels: int = 128               # Number of mel filterbanks (librosa default)

    # --- Derived feature shape ---
    # Output: (3, n_mfcc, T)  where channels = [MFCC, Delta, Delta-Delta]

    @property
    def num_channels(self) -> int:
        return 3

    @property
    def num_features(self) -> int:
        return self.n_mfcc


@dataclass
class ModelConfig:
    """Model architecture and training hyperparameters."""

    # --- Embedding ---
    audio_embedding_dim: int = 128   # Output embedding dimension for audio encoder

    # --- Conv2D channels ---
    conv_channels: list = field(default_factory=lambda: [32, 64, 128])

    # --- Classifier ---
    num_classes: int = 2             # SCAM (1), LEGITIMATE (0)
    classifier_dropout: float = 0.3

    # --- Training ---
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    batch_size: int = 32
    epochs: int = 30
    num_workers: int = 0             # DataLoader workers (0 = main process, required for Windows)

    # --- LR Scheduler ---
    lr_patience: int = 3
    lr_factor: float = 0.5

    # --- Early Stopping ---
    early_stop_patience: int = 5
    early_stop_monitor: str = "val_f1"  # Metric to monitor

    # --- Mixed Precision ---
    use_amp: bool = True             # Automatic Mixed Precision

    # --- Dataset Split ---
    train_split: float = 0.80
    val_split: float = 0.10
    test_split: float = 0.10         # remainder

    # --- Random Seed ---
    seed: int = 42


@dataclass
class PathConfig:
    """File system paths for the project."""

    # --- Project Root ---
    project_root: str = os.path.dirname(os.path.abspath(__file__))

    # --- Dataset ---
    dataset_root: str = r"D:\ScamDetectProj\DialogueGen\ScamCallSynth\Main\EdgeCallSynth\dataset_output\audio"

    # --- Output Directories ---
    outputs_dir: str = ""
    checkpoints_dir: str = ""

    # --- Output files ---
    dataset_stats_json: str = ""
    duration_histogram_png: str = ""
    train_csv: str = ""
    val_csv: str = ""
    test_csv: str = ""
    metrics_json: str = ""
    confusion_matrix_png: str = ""
    best_model_dir: str = ""
    embeddings_npy: str = ""
    onnx_path: str = ""
    torchscript_path: str = ""

    def __post_init__(self):
        self.outputs_dir = os.path.join(self.project_root, "outputs")
        self.checkpoints_dir = os.path.join(self.project_root, "checkpoints")

        self.dataset_stats_json = os.path.join(self.outputs_dir, "dataset_stats.json")
        self.duration_histogram_png = os.path.join(self.outputs_dir, "duration_histogram.png")
        self.train_csv = os.path.join(self.outputs_dir, "train.csv")
        self.val_csv = os.path.join(self.outputs_dir, "val.csv")
        self.test_csv = os.path.join(self.outputs_dir, "test.csv")
        self.metrics_json = os.path.join(self.outputs_dir, "audio_metrics.json")
        self.confusion_matrix_png = os.path.join(self.outputs_dir, "audio_confusion_matrix.png")
        self.best_model_dir = os.path.join(self.checkpoints_dir, "audio_best_model")
        self.embeddings_npy = os.path.join(self.outputs_dir, "audio_embeddings.npy")
        self.onnx_path = os.path.join(self.outputs_dir, "audio_encoder.onnx")
        self.torchscript_path = os.path.join(self.outputs_dir, "audio_encoder.pt")


# Singleton instances
audio_cfg = AudioConfig()
model_cfg = ModelConfig()
path_cfg = PathConfig()
