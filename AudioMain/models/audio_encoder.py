"""
AudioEncoder: A Conv2D-based encoder that maps MFCC features to 128-dimensional embeddings.

Architecture (as specified):
    Input: (B, 3, 40, T)  MFCC + Delta + Delta-Delta
    ↓
    Conv2D(32, kernel=3) → BatchNorm2D → ReLU → MaxPool2D(2)
    ↓
    Conv2D(64, kernel=3) → BatchNorm2D → ReLU → MaxPool2D(2)
    ↓
    Conv2D(128, kernel=3) → BatchNorm2D → ReLU
    ↓
    Global Average Pooling (adaptive)
    ↓
    Linear → 128-D Audio Embedding

The encoder is kept separate from classification logic for future multimodal fusion.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import audio_cfg, model_cfg


class AudioEncoder(nn.Module):
    """
    Convolutional audio encoder that produces a 128-dimensional embedding.

    This encoder is designed to be reusable — it outputs embeddings that can
    later be fused with MiniLM (384-D) text embeddings in a multimodal system.

    Input shape:  (batch, 3, 40, T)
    Output shape: (batch, 128)
    """

    def __init__(
        self,
        in_channels: int = 3,
        embedding_dim: int = 128,
        conv_channels: list = None,
        input_freq_bins: int = 40,  # n_mfcc
    ):
        """
        Initialize the AudioEncoder.

        Args:
            in_channels: Number of input channels (3: MFCC + Delta + Delta-Delta).
            embedding_dim: Output embedding dimension (default 128).
            conv_channels: List of channel counts for each Conv2D layer.
            input_freq_bins: Number of frequency bins (MFCC coefficients).
        """
        super().__init__()

        if conv_channels is None:
            conv_channels = [32, 64, 128]

        self.embedding_dim = embedding_dim
        self.in_channels = in_channels

        # --- Conv Block 1 ---
        self.conv1 = nn.Conv2d(in_channels, conv_channels[0], kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(conv_channels[0])
        self.pool1 = nn.MaxPool2d(kernel_size=2)

        # --- Conv Block 2 ---
        self.conv2 = nn.Conv2d(conv_channels[0], conv_channels[1], kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(conv_channels[1])
        self.pool2 = nn.MaxPool2d(kernel_size=2)

        # --- Conv Block 3 ---
        self.conv3 = nn.Conv2d(conv_channels[1], conv_channels[2], kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(conv_channels[2])

        # --- Global Average Pooling → Embedding ---
        self.gap = nn.AdaptiveAvgPool2d((1, 1))  # → (B, 128, 1, 1)
        self.fc_embed = nn.Linear(conv_channels[2], embedding_dim)

        self._init_weights()

    def _init_weights(self):
        """Initialize weights with Kaiming normal for Conv layers."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the encoder.

        Args:
            x: Input tensor of shape (batch, 3, 40, T).

        Returns:
            Embedding tensor of shape (batch, 128).
        """
        # Block 1
        x = self.conv1(x)       # (B, 32, 40, T)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.pool1(x)       # (B, 32, 20, T//2)

        # Block 2
        x = self.conv2(x)       # (B, 64, 20, T//2)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.pool2(x)       # (B, 64, 10, T//4)

        # Block 3
        x = self.conv3(x)       # (B, 128, 10, T//4)
        x = self.bn3(x)
        x = F.relu(x)

        # Global Average Pooling
        x = self.gap(x)         # (B, 128, 1, 1)
        x = x.view(x.size(0), -1)  # (B, 128)

        # Embedding projection
        x = self.fc_embed(x)    # (B, 128)

        return x
