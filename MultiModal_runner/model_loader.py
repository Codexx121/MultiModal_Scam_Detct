"""
Model Loader — loads all three models ONCE at startup.

Caches models in memory. Uses torch.no_grad() and model.eval() for all inference.
Falls back to PyTorch checkpoints (no ONNX models available yet).

Models loaded:
  1. MiniLM (ScamClassifier)  → 384-D text embeddings via .encode()
  2. AudioEncoder              → 128-D audio embeddings via .forward()
  3. FusionMLP                 → scam/legit probabilities from 512-D fusion vector
"""

from __future__ import annotations

import logging
import importlib.util
from pathlib import Path
from typing import Tuple, Optional

import torch
import torch.nn as nn
import sys
# AutoTokenizer import deferred to _load_text_model() — it's slow (~49s)

# Use absolute import to avoid conflict with AudioMain/config.py
import config as _runner_config
cfg = _runner_config.cfg


def _import_from_path(module_name: str, file_path: Path):
    """Safe cross-project import without sys.path pollution."""
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

logger = logging.getLogger(__name__)

# ── Module-level cache ──────────────────────────────────────────────────────
_text_model: Optional[nn.Module] = None
_text_tokenizer: Optional[AutoTokenizer] = None
_audio_encoder: Optional[nn.Module] = None
_fusion_model: Optional[nn.Module] = None
_device: Optional[torch.device] = None
_loaded: bool = False


def get_device() -> torch.device:
    """Detect best available device: CUDA → CPU."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info(f"Using CUDA: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        logger.info("Using CPU")
    return device


# ═══════════════════════════════════════════════════════════════════════════════
# MiniLM Text Encoder
# ═══════════════════════════════════════════════════════════════════════════════

def _load_text_model(device: torch.device) -> Tuple[nn.Module, object]:
    """
    Load the fine-tuned MiniLM from the local checkpoint.

    Bypasses DetectionMain/src/model.py (which triggers a slow 49s
    AutoTokenizer import). Loads MiniLM directly from HF cache and
    applies fine-tuned weights from model.safetensors.

    Returns:
        (model, tokenizer) — model in eval mode on device.
        Model has an .encode() method returning 384-D embeddings.
    """
    from safetensors.torch import load_file as load_safetensors

    checkpoint_dir = Path(cfg.MINILM_CHECKPOINT_DIR)
    logger.info(f"Loading MiniLM from {checkpoint_dir}")

    # ── Load tokenizer from local checkpoint ───────────────────────────
    from transformers import PreTrainedTokenizerFast as _PTF
    if (checkpoint_dir / "tokenizer.json").exists():
        tokenizer = _PTF.from_pretrained(str(checkpoint_dir))
        logger.info("  Tokenizer loaded from checkpoint directory")
    else:
        tokenizer = _PTF.from_pretrained(cfg.MINILM_MODEL_NAME)
        logger.info(f"  Tokenizer loaded from {cfg.MINILM_MODEL_NAME}")

    # ── Load base MiniLM encoder from HF cache (local, no download) ────
    logger.info("  Loading base MiniLM encoder from cache...")
    from transformers import AutoModel
    encoder = AutoModel.from_pretrained(
        cfg.MINILM_MODEL_NAME,
        output_hidden_states=False,
        output_attentions=False,
        local_files_only=True,  # model already cached locally
    )

    # ── Build a lightweight wrapper matching ScamClassifier API ────────
    class _MiniLMEmbedder(nn.Module):
        """MiniLM + MeanPooling → 384-D embeddings (fused with fine-tuned head)."""
        def __init__(self, encoder, embedding_dim=384, num_labels=2, dropout=0.2):
            super().__init__()
            self.encoder = encoder
            self.embedding_dim = embedding_dim
            self.dropout = nn.Dropout(dropout)
            self.classifier = nn.Linear(embedding_dim, num_labels)

        def _mean_pool(self, token_embeds, attention_mask):
            mask = attention_mask.unsqueeze(-1).expand(token_embeds.size()).float()
            return (token_embeds * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)

        def forward(self, input_ids, attention_mask, labels=None):
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            pooled = self._mean_pool(out.last_hidden_state, attention_mask)
            pooled = self.dropout(pooled)
            logits = self.classifier(pooled)
            result = {"logits": logits}
            if labels is not None:
                result["loss"] = torch.nn.functional.cross_entropy(logits, labels)
            return result

        @torch.no_grad()
        def encode(self, input_ids, attention_mask):
            """Return 384-D embeddings (matching ScamClassifier API)."""
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            return self._mean_pool(out.last_hidden_state, attention_mask)

    model = _MiniLMEmbedder(encoder)

    # ── Load fine-tuned weights ────────────────────────────────────────
    safetensors_path = checkpoint_dir / "model.safetensors"
    bin_path = checkpoint_dir / "pytorch_model.bin"

    if safetensors_path.exists():
        state_dict = load_safetensors(str(safetensors_path))
        logger.info("  Loaded weights from model.safetensors")
    elif bin_path.exists():
        state_dict = torch.load(bin_path, map_location="cpu", weights_only=True)
        logger.info("  Loaded weights from pytorch_model.bin")
    else:
        raise FileNotFoundError(
            f"No model weights found in {checkpoint_dir}. "
            "Expected model.safetensors or pytorch_model.bin."
        )

    # Strip 'module.' prefix if present (from DataParallel/DDP wrappers)
    clean_state = {}
    for k, v in state_dict.items():
        clean_state[k.removeprefix("module.")] = v

    model.load_state_dict(clean_state, strict=False)
    model.to(device)
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"  MiniLM loaded: {total_params:,} params on {device}")

    return model, tokenizer


# ═══════════════════════════════════════════════════════════════════════════════
# Audio Encoder
# ═══════════════════════════════════════════════════════════════════════════════

def _load_audio_encoder(device: torch.device) -> nn.Module:
    """
    Load the trained AudioEncoder from checkpoint.

    Uses importlib to avoid module cache conflicts (AudioMain/config.py
    would collide with our MultiModal_runner/config.py).

    Returns: AudioEncoder in eval mode on device.
    """
    logger.info("Loading AudioEncoder...")

    # Step 1: Import AudioMain/config.py under a unique name
    audio_config_path = Path("D:/ScamDetectProj/AudioMain/config.py")
    spec_cfg = importlib.util.spec_from_file_location(
        "audio_main_config", str(audio_config_path)
    )
    audio_cfg_mod = importlib.util.module_from_spec(spec_cfg)
    # Inject into sys.modules so 'from config import ...' inside audio_encoder resolves
    sys.modules["audio_main_config"] = audio_cfg_mod
    # Also inject as 'config' temporarily for the AudioMain module's import chain
    _saved_config = sys.modules.get("config")
    sys.modules["config"] = audio_cfg_mod
    try:
        spec_cfg.loader.exec_module(audio_cfg_mod)
    finally:
        if _saved_config is not None:
            sys.modules["config"] = _saved_config
        else:
            sys.modules.pop("config", None)

    # Step 2: Import AudioMain/models/audio_encoder.py under unique name
    _saved_path = list(sys.path)
    sys.path.insert(0, "D:/ScamDetectProj/AudioMain")
    # Re-inject the audio config so 'from config import ...' works
    sys.modules["config"] = audio_cfg_mod
    try:
        from models.audio_encoder import AudioEncoder
    finally:
        sys.path[:] = _saved_path
        if _saved_config is not None:
            sys.modules["config"] = _saved_config
        else:
            sys.modules.pop("config", None)

    checkpoint_path = cfg.AUDIO_CHECKPOINT_PATH
    logger.info(f"Loading AudioEncoder from {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    # Get config from checkpoint (or use defaults)
    ckpt_cfg = checkpoint.get("config", {})
    embedding_dim = ckpt_cfg.get("embedding_dim", cfg.AUDIO_EMBEDDING_DIM)

    # Build encoder
    encoder = AudioEncoder(embedding_dim=embedding_dim)

    # Load encoder weights (prefer encoder_state_dict, fallback to model_state_dict)
    if "encoder_state_dict" in checkpoint:
        encoder.load_state_dict(checkpoint["encoder_state_dict"])
        logger.info("  Loaded encoder_state_dict")
    elif "model_state_dict" in checkpoint:
        # Model state includes classifier — try stripping classifier keys
        full_state = checkpoint["model_state_dict"]
        encoder_state = {
            k.removeprefix("encoder."): v
            for k, v in full_state.items()
            if k.startswith("encoder.")
        }
        if encoder_state:
            encoder.load_state_dict(encoder_state)
            logger.info("  Extracted encoder weights from model_state_dict")
        else:
            # Fallback: try loading full state_dict with strict=False
            encoder.load_state_dict(full_state, strict=False)
            logger.info("  Loaded full state_dict (strict=False)")

    encoder.to(device)
    encoder.eval()

    total_params = sum(p.numel() for p in encoder.parameters())
    logger.info(f"  AudioEncoder loaded: {total_params:,} params on {device}")

    return encoder


# ═══════════════════════════════════════════════════════════════════════════════
# FusionMLP
# ═══════════════════════════════════════════════════════════════════════════════

def _load_fusion_model(device: torch.device) -> nn.Module:
    """
    Load the trained FusionMLP from checkpoint.

    Architecture: 512 → 256 → 64 → 2
    Uses importlib for safe cross-project import.
    """
    logger.info("Loading FusionMLP...")

    # Import FusionMLP with safe path handling
    _saved_path = list(sys.path)
    sys.path.insert(0, "D:/ScamDetectProj/FusionMLP")
    try:
        from fusion.fusion_model import FusionMLP
    finally:
        sys.path[:] = _saved_path

    checkpoint_path = cfg.FUSION_CHECKPOINT_PATH
    logger.info(f"Loading FusionMLP from {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    # Get architecture config from checkpoint (or use defaults)
    ckpt_cfg = checkpoint.get("config", {})
    model = FusionMLP(
        input_dim=ckpt_cfg.get("input_dim", cfg.FUSION_EMBEDDING_DIM),
        hidden_dim_1=ckpt_cfg.get("hidden_dim_1", cfg.FUSION_HIDDEN_DIM_1),
        hidden_dim_2=ckpt_cfg.get("hidden_dim_2", cfg.FUSION_HIDDEN_DIM_2),
        dropout_1=ckpt_cfg.get("dropout_1", cfg.FUSION_DROPOUT_1),
        dropout_2=ckpt_cfg.get("dropout_2", cfg.FUSION_DROPOUT_2),
        num_classes=ckpt_cfg.get("num_classes", cfg.FUSION_NUM_CLASSES),
    )

    # Load weights
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint, strict=False)

    model.to(device)
    model.eval()

    best_f1 = checkpoint.get("best_val_f1", "N/A")
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(
        f"  FusionMLP loaded: {total_params:,} params, "
        f"best_val_f1={best_f1} on {device}"
    )

    return model


# ═══════════════════════════════════════════════════════════════════════════════
# Public API — load everything once
# ═══════════════════════════════════════════════════════════════════════════════

def load_all_models() -> Tuple[nn.Module, object, nn.Module, nn.Module, torch.device]:
    """
    Load all three models once. Subsequent calls return cached instances.

    Returns:
        (text_model, tokenizer, audio_encoder, fusion_model, device)
    """
    global _text_model, _text_tokenizer, _audio_encoder, _fusion_model, _device, _loaded

    if _loaded:
        return _text_model, _text_tokenizer, _audio_encoder, _fusion_model, _device

    logger.info("=" * 60)
    logger.info("LOADING ALL MODELS (one-time initialization)")
    logger.info("=" * 60)

    _device = get_device()

    # 1. MiniLM text encoder
    _text_model, _text_tokenizer = _load_text_model(_device)

    # 2. Audio encoder
    _audio_encoder = _load_audio_encoder(_device)

    # 3. FusionMLP
    _fusion_model = _load_fusion_model(_device)

    _loaded = True
    logger.info("=" * 60)
    logger.info("ALL MODELS LOADED — ready for inference")
    logger.info("=" * 60)

    return _text_model, _text_tokenizer, _audio_encoder, _fusion_model, _device


def unload_models() -> None:
    """Release all cached models (useful for testing)."""
    global _text_model, _text_tokenizer, _audio_encoder, _fusion_model, _device, _loaded
    _text_model = None
    _text_tokenizer = None
    _audio_encoder = None
    _fusion_model = None
    _device = None
    _loaded = False
    logger.info("All models unloaded.")
