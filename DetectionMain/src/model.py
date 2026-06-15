"""
Model definition for scam call text classification.

Architecture:
  MiniLM Encoder (sentence-transformers/all-MiniLM-L6-v2)
  → Mean Pooling
  → Dropout(0.2)
  → Linear(384 → 2)

The encoder produces 384-D embeddings that can later be fused with
audio features (128-D) for multimodal classification.

The full model is fine-tuned (MiniLM is NOT frozen).
"""

import logging
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AutoConfig,
    AutoModel,
    AutoTokenizer,
    PreTrainedModel,
)

from src.config import Config

logger = logging.getLogger(__name__)


class MeanPooling(nn.Module):
    """Mean pooling of token embeddings, respecting attention masks."""

    def forward(self, token_embeddings: torch.Tensor,
                attention_mask: torch.Tensor) -> torch.Tensor:
        # Expand mask to match embedding dimensions
        mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        # Sum masked embeddings and divide by mask sum
        masked_sum = torch.sum(token_embeddings * mask, dim=1)
        mask_sum = torch.clamp(mask.sum(dim=1), min=1e-9)
        return masked_sum / mask_sum


class ScamClassifier(nn.Module):
    """
    Scam call text classifier.

    The forward() method returns classification logits.
    The encode() method returns 384-D embeddings for multimodal fusion.
    """

    def __init__(
        self,
        model_name: str = Config.MODEL_NAME,
        embedding_dim: int = Config.EMBEDDING_DIM,
        num_labels: int = Config.NUM_LABELS,
        dropout_rate: float = Config.DROPOUT_RATE,
    ) -> None:
        super().__init__()

        logger.info(f"Loading MiniLM encoder: {model_name}")

        # Load the pre-trained MiniLM transformer
        self.encoder: PreTrainedModel = AutoModel.from_pretrained(
            model_name,
            output_hidden_states=False,
            output_attentions=False,
        )

        # Mean pooling layer
        self.pooler = MeanPooling()

        # Dropout for regularization
        self.dropout = nn.Dropout(dropout_rate)

        # Classification head
        self.classifier = nn.Linear(embedding_dim, num_labels)

        # Store dimensions for multimodal compatibility
        self.embedding_dim = embedding_dim
        self.num_labels = num_labels

        logger.info(
            f"Model initialized: MiniLM(384) → Dropout({dropout_rate}) "
            f"→ Linear(384 → {num_labels})"
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        Forward pass for classification.

        Args:
            input_ids: Token indices [batch_size, seq_len].
            attention_mask: Attention mask [batch_size, seq_len].
            labels: Optional ground-truth labels [batch_size] for loss computation.

        Returns:
            Dict with 'logits' and optionally 'loss'.
        """
        # Get token embeddings from MiniLM
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        token_embeddings = outputs.last_hidden_state  # (batch, seq_len, 384)

        # Mean pooling
        pooled = self.pooler(token_embeddings, attention_mask)  # (batch, 384)

        # Dropout
        pooled = self.dropout(pooled)

        # Classification
        logits = self.classifier(pooled)  # (batch, 2)

        result = {"logits": logits}

        if labels is not None:
            loss = F.cross_entropy(logits, labels)
            result["loss"] = loss

        return result

    def encode(self, input_ids: torch.Tensor,
               attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Extract 384-D embeddings for multimodal fusion.

        Args:
            input_ids: Token indices [batch_size, seq_len].
            attention_mask: Attention mask [batch_size, seq_len].

        Returns:
            Embeddings tensor of shape [batch_size, 384].
        """
        with torch.no_grad():
            outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            token_embeddings = outputs.last_hidden_state
            pooled = self.pooler(token_embeddings, attention_mask)
        return pooled

    @torch.no_grad()
    def predict_proba(self, input_ids: torch.Tensor,
                      attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Get softmax probabilities for each class.

        Args:
            input_ids: Token indices [batch_size, seq_len].
            attention_mask: Attention mask [batch_size, seq_len].

        Returns:
            Probabilities tensor of shape [batch_size, 2].
        """
        logits = self.forward(input_ids, attention_mask)["logits"]
        return F.softmax(logits, dim=-1)


def load_pretrained_tokenizer(model_name: str = Config.MODEL_NAME):
    """
    Load the MiniLM tokenizer.

    Args:
        model_name: Hugging Face model name.

    Returns:
        PreTrainedTokenizer instance.
    """
    logger.info(f"Loading tokenizer: {model_name}")
    return AutoTokenizer.from_pretrained(model_name)
