"""
FusionMLP — A lightweight MLP that classifies concatenated text+audio embeddings.

Architecture:
    512 → Linear(512,256) → ReLU → Dropout(0.3)
        → Linear(256,64)  → ReLU → Dropout(0.2)
        → Linear(64,2)    → logits

Input:  fusion vector of shape (batch, 512)  [384-D text + 128-D audio]
Output: logits of shape (batch, 2)            [SCAM / LEGITIMATE]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from fusion.config import cfg


class FusionMLP(nn.Module):
    """
    Multimodal fusion classifier.

    Takes pre-computed fusion embeddings (512-D) and classifies them as SCAM or LEGITIMATE.
    Designed to be trained standalone — no MiniLM or AudioEncoder dependency at training time.
    """

    def __init__(
        self,
        input_dim: int = cfg.FUSION_EMBEDDING_DIM,
        hidden_dim_1: int = cfg.HIDDEN_DIM_1,
        hidden_dim_2: int = cfg.HIDDEN_DIM_2,
        dropout_1: float = cfg.DROPOUT_1,
        dropout_2: float = cfg.DROPOUT_2,
        num_classes: int = cfg.NUM_CLASSES,
    ) -> None:
        super().__init__()

        self.input_dim = input_dim
        self.num_classes = num_classes

        # Layer 1
        self.fc1 = nn.Linear(input_dim, hidden_dim_1)
        self.dropout1 = nn.Dropout(dropout_1)

        # Layer 2
        self.fc2 = nn.Linear(hidden_dim_1, hidden_dim_2)
        self.dropout2 = nn.Dropout(dropout_2)

        # Output
        self.fc3 = nn.Linear(hidden_dim_2, num_classes)

        self._init_weights()

    def _init_weights(self):
        """Kaiming normal init for Linear layers."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Fusion embeddings of shape (batch, 512).

        Returns:
            Logits of shape (batch, 2).
        """
        x = self.fc1(x)          # (B, 256)
        x = F.relu(x)
        x = self.dropout1(x)

        x = self.fc2(x)          # (B, 64)
        x = F.relu(x)
        x = self.dropout2(x)

        x = self.fc3(x)          # (B, 2)
        return x

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> tuple:
        """
        Predict class and confidence for inference.

        Args:
            x: Fusion embeddings of shape (batch, 512).

        Returns:
            (predicted_class_indices, probabilities) — both of shape (batch,).
        """
        self.eval()
        logits = self.forward(x)
        probs = F.softmax(logits, dim=-1)
        preds = torch.argmax(probs, dim=-1)
        return preds, probs
