"""
AudioClassifier: Wraps AudioEncoder with a classification head.

Architecture:
    Audio Embedding (128-D)
    ↓
    Dropout(0.3)
    ↓
    Linear(128 → 2)

The encoder and classifier are kept separate for future multimodal fusion.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.audio_encoder import AudioEncoder
from config import model_cfg


class AudioClassifier(nn.Module):
    """
    Full classification model: AudioEncoder → Dropout → Linear → Logits.

    The encoder can be extracted independently for embedding extraction.
    """

    def __init__(
        self,
        encoder: AudioEncoder = None,
        embedding_dim: int = 128,
        num_classes: int = 2,
        dropout: float = 0.3,
    ):
        """
        Initialize the AudioClassifier.

        Args:
            encoder: Pre-built AudioEncoder (created if None).
            embedding_dim: Dimension of the audio embedding.
            num_classes: Number of output classes (2: SCAM/LEGITIMATE).
            dropout: Dropout probability before the classification head.
        """
        super().__init__()

        self.encoder = encoder if encoder is not None else AudioEncoder(
            embedding_dim=embedding_dim,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: encode → dropout → classify.

        Args:
            x: Input tensor of shape (batch, 3, 40, T).

        Returns:
            Logits of shape (batch, 2).
        """
        embedding = self.encoder(x)           # (B, 128)
        embedding = self.dropout(embedding)    # (B, 128)
        logits = self.classifier(embedding)    # (B, 2)
        return logits

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract embeddings only (no classification head).

        Args:
            x: Input tensor of shape (batch, 3, 40, T).

        Returns:
            Embedding tensor of shape (batch, 128).
        """
        return self.encoder(x)
