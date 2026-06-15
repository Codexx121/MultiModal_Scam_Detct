"""
Fusion Inference — the core per-window multimodal inference pipeline.

Pipeline per window:
  1. Audio chunk  → Vosk ASR       → transcript
  2. Transcript   → MiniLM.encode  → 384-D text embedding
  3. Same chunk   → AudioEncoder   → 128-D audio embedding
  4. Concatenate  (384 + 128)     → 512-D fusion vector
  5. FusionMLP    → scam / legit probabilities

All inference uses torch.no_grad() and model.eval().
"""

import logging
from typing import Dict, Tuple
from dataclasses import dataclass

import torch
import torch.nn.functional as F
import numpy as np
import soundfile as sf

from config import cfg

logger = logging.getLogger(__name__)


@dataclass
class WindowResult:
    """Output for a single sliding window."""
    window_num: int
    start_sec: float
    end_sec: float
    transcript: str
    scam_prob: float
    legit_prob: float
    running_risk: float = 0.0
    alert: bool = False


# ═══════════════════════════════════════════════════════════════════════════════
# Audio Feature Extraction
# ═══════════════════════════════════════════════════════════════════════════════

def extract_mfcc_features(
    waveform: np.ndarray,
    sr: int = cfg.AUDIO_TARGET_SR,
) -> torch.Tensor:
    """
    Extract 3-channel MFCC features from a waveform chunk.

    Produces (3, n_mfcc, T) where channels = [MFCC, Delta, Delta-Delta].

    Args:
        waveform: 1-D numpy float array of audio samples.
        sr: Sample rate.

    Returns:
        FloatTensor of shape (3, 40, T_frames).
    """
    import librosa

    # Ensure float64 for librosa
    audio_np = waveform.astype(np.float64)

    # MFCC
    mfcc = librosa.feature.mfcc(
        y=audio_np,
        sr=sr,
        n_mfcc=cfg.AUDIO_N_MFCC,
        n_fft=cfg.AUDIO_N_FFT,
        hop_length=cfg.AUDIO_HOP_LENGTH,
    )  # (n_mfcc, T)

    # Delta (first derivative)
    delta_mfcc = librosa.feature.delta(mfcc, width=9, order=1)

    # Delta-Delta (second derivative)
    delta2_mfcc = librosa.feature.delta(mfcc, width=9, order=2)

    # Stack: (3, n_mfcc, T)
    features = np.stack([mfcc, delta_mfcc, delta2_mfcc], axis=0)

    return torch.from_numpy(features).float()


# ═══════════════════════════════════════════════════════════════════════════════
# Text Embedding
# ═══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def get_text_embedding(
    transcript: str,
    text_model,
    tokenizer,
    device: torch.device,
) -> torch.Tensor:
    """
    Encode a transcript into a 384-D text embedding using MiniLM.

    Args:
        transcript: The transcribed text.
        text_model: ScamClassifier (MiniLM-based).
        tokenizer: MiniLM tokenizer.
        device: Torch device.

    Returns:
        FloatTensor of shape (1, 384).
    """
    if not transcript or not transcript.strip():
        # Empty transcript → zero embedding
        return torch.zeros(1, cfg.TEXT_EMBEDDING_DIM, device=device)

    # Tokenize
    encoding = tokenizer(
        transcript,
        truncation=True,
        padding="max_length",
        max_length=cfg.TEXT_MAX_LENGTH,
        return_tensors="pt",
    )

    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    # Get embedding using the model's encode() method
    text_model.eval()
    embedding = text_model.encode(input_ids, attention_mask)  # (1, 384)

    return embedding


# ═══════════════════════════════════════════════════════════════════════════════
# Audio Embedding
# ═══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def get_audio_embedding(
    wav_path: str,
    start_sec: float,
    end_sec: float,
    audio_encoder,
    device: torch.device,
) -> torch.Tensor:
    """
    Extract a 128-D audio embedding from a time range of a WAV file.

    Args:
        wav_path: Path to the WAV file.
        start_sec: Start time in seconds.
        end_sec: End time in seconds.
        audio_encoder: Trained AudioEncoder model.
        device: Torch device.

    Returns:
        FloatTensor of shape (1, 128).
    """
    # Read audio chunk
    info = sf.info(wav_path)
    sr = info.samplerate

    start_frame = int(start_sec * sr)
    end_frame = int(end_sec * sr)
    end_frame = min(end_frame, info.frames)

    frames_to_read = end_frame - start_frame
    if frames_to_read <= 0:
        return torch.zeros(1, cfg.AUDIO_EMBEDDING_DIM, device=device)

    waveform, _ = sf.read(
        wav_path,
        start=start_frame,
        stop=end_frame,
        dtype="float32",
    )

    # Convert to mono
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)

    # Normalize
    peak = np.abs(waveform).max()
    if peak > 0:
        waveform = waveform / peak

    # Extract MFCC features
    features = extract_mfcc_features(waveform, sr=sr)  # (3, 40, T)

    # Add batch dim and move to device
    features = features.unsqueeze(0).to(device)  # (1, 3, 40, T)

    # Get embedding
    audio_encoder.eval()
    embedding = audio_encoder(features)  # (1, 128)

    return embedding


# ═══════════════════════════════════════════════════════════════════════════════
# Fusion Inference (core pipeline for one window)
# ═══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def run_window_inference(
    wav_path: str,
    start_sec: float,
    end_sec: float,
    transcript: str,
    text_model,
    tokenizer,
    audio_encoder,
    fusion_model,
    device: torch.device,
) -> Tuple[float, float]:
    """
    Run the full multimodal pipeline on a single window.

    Args:
        wav_path: Path to the WAV file.
        start_sec: Window start time.
        end_sec: Window end time.
        transcript: Pre-transcribed text for this window.
        text_model: MiniLM model.
        tokenizer: MiniLM tokenizer.
        audio_encoder: AudioEncoder model.
        fusion_model: FusionMLP model.
        device: Torch device.

    Returns:
        (scam_probability, legitimate_probability).
    """
    # 1. Text embedding
    text_emb = get_text_embedding(transcript, text_model, tokenizer, device)

    # 2. Audio embedding
    audio_emb = get_audio_embedding(
        wav_path, start_sec, end_sec, audio_encoder, device
    )

    # 3. Concatenate → 512-D fusion vector
    fusion_vec = torch.cat([text_emb, audio_emb], dim=1)  # (1, 512)

    # 4. FusionMLP → logits → probabilities
    fusion_model.eval()
    logits = fusion_model(fusion_vec)  # (1, 2)
    probs = F.softmax(logits, dim=1).squeeze(0)  # (2,)

    legit_prob = float(probs[0].cpu())
    scam_prob = float(probs[1].cpu())

    return scam_prob, legit_prob


def compute_running_risk(recent_probs: list, window_size: int = None) -> float:
    """
    Compute rolling risk score as the mean of the last N scam probabilities.

    Args:
        recent_probs: List of scam probabilities from recent windows (most recent last).
        window_size: Number of windows to average (default: cfg.RISK_WINDOW_SIZE).

    Returns:
        Running risk score (0.0–1.0).
    """
    if window_size is None:
        window_size = cfg.RISK_WINDOW_SIZE
    if not recent_probs:
        return 0.0
    window = recent_probs[-window_size:]
    return float(np.mean(window))
