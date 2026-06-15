"""
Feature extraction: compute MFCC, Delta, and Delta-Delta from preprocessed audio.

Uses librosa for efficient CPU-based MFCC extraction.

Produces a (3, n_mfcc, T) tensor where channels are:
    Channel 0 = MFCC
    Channel 1 = Delta MFCC
    Channel 2 = Delta-Delta MFCC
"""

import os
import hashlib
import logging
from typing import Optional

import numpy as np
import torch
import librosa

from config import audio_cfg, path_cfg

logger = logging.getLogger(__name__)


def extract_mfcc_features(
    waveform: torch.Tensor,
    sr: int = 22050,
    n_mfcc: int = audio_cfg.n_mfcc,
    n_fft: int = audio_cfg.n_fft,
    hop_length: int = audio_cfg.hop_length,
) -> torch.Tensor:
    """
    Extract 3-channel MFCC features using librosa.

    Args:
        waveform: FloatTensor of shape (1, num_samples) or (num_samples,).
        sr: Sample rate of the audio (uses file's original sample rate).
        n_mfcc: Number of MFCC coefficients.
        n_fft: FFT window size.
        hop_length: Hop length between frames.

    Returns:
        FloatTensor of shape (3, n_mfcc, T) where T = number of time frames.
    """
    # Convert to numpy for librosa
    audio_np = waveform.squeeze().numpy().astype(np.float64)

    # --- MFCC ---
    mfcc = librosa.feature.mfcc(
        y=audio_np,
        sr=sr,
        n_mfcc=n_mfcc,
        n_fft=n_fft,
        hop_length=hop_length,
    )  # shape: (n_mfcc, T)

    # --- Delta MFCC (first derivative) ---
    delta_mfcc = librosa.feature.delta(mfcc, width=9, order=1)  # shape: (n_mfcc, T)

    # --- Delta-Delta MFCC (second derivative) ---
    delta2_mfcc = librosa.feature.delta(mfcc, width=9, order=2)  # shape: (n_mfcc, T)

    # Stack into channels: (3, n_mfcc, T)
    feature_tensor = np.stack([mfcc, delta_mfcc, delta2_mfcc], axis=0)  # (3, n_mfcc, T)

    return torch.from_numpy(feature_tensor).float()


def get_cache_path(filepath: str, cache_dir: str = None) -> str:
    """
    Get the expected cache path for a given WAV file's features.

    Args:
        filepath: Path to the WAV file.
        cache_dir: Cache directory (defaults to outputs/cached_features).

    Returns:
        Path to the cached .pt file.
    """
    if cache_dir is None:
        cache_dir = os.path.join(path_cfg.outputs_dir, "cached_features")
    os.makedirs(cache_dir, exist_ok=True)

    # Use a hash of absolute path to create unique filename
    abs_path = os.path.abspath(filepath)
    hash_str = hashlib.md5(abs_path.encode("utf-8")).hexdigest()
    filename = os.path.basename(filepath).replace(".wav", "")
    return os.path.join(cache_dir, f"{filename}_{hash_str}.pt")


def extract_and_cache(filepath: str) -> torch.Tensor:
    """
    Extract MFCC features with caching. If a cached feature file exists, load it.
    Otherwise, compute and save to cache.

    Args:
        filepath: Path to the WAV file.

    Returns:
        FloatTensor of shape (3, n_mfcc, T).
    """
    cache_path = get_cache_path(filepath)

    # Try loading from cache
    if os.path.exists(cache_path):
        try:
            return torch.load(cache_path, weights_only=True)
        except Exception as e:
            logger.warning(f"Failed to load cached features for {filepath}: {e}")

    # Compute features
    from data.preprocessing import load_and_preprocess

    waveform, sr = load_and_preprocess(filepath)
    features = extract_mfcc_features(waveform, sr=sr)

    # Save to cache
    try:
        torch.save(features, cache_path)
    except Exception as e:
        logger.warning(f"Failed to cache features for {filepath}: {e}")

    return features
