"""
Audio preprocessing: load WAV, convert to mono, normalize amplitude.
Preserves original sample rate (no resampling) for performance.
"""

import logging
from typing import Optional, Tuple

import numpy as np
import torch
import soundfile as sf

from config import audio_cfg

logger = logging.getLogger(__name__)


def load_and_preprocess(
    filepath: str,
    mono: bool = audio_cfg.mono,
    normalize: bool = audio_cfg.normalize,
) -> Tuple[torch.Tensor, int]:
    """
    Load a WAV file, convert to mono, and normalize amplitude.
    Preserves the original sample rate of the file for efficiency.

    Args:
        filepath: Path to the WAV file.
        mono: If True, convert to mono by averaging channels.
        normalize: If True, normalize amplitude to [-1, 1].

    Returns:
        Tuple of (waveform FloatTensor with shape (1, num_samples), sample_rate).
    """
    try:
        waveform, orig_sr = sf.read(filepath)
    except Exception as e:
        logger.error(f"Failed to load {filepath}: {e}")
        raise

    # Ensure float32
    waveform = np.asarray(waveform, dtype=np.float32)

    # Convert to mono
    if mono and waveform.ndim > 1:
        waveform = waveform.mean(axis=1)

    # Normalize amplitude
    if normalize:
        peak = np.abs(waveform).max()
        if peak > 0:
            waveform = waveform / peak

    # Convert to torch tensor with shape (1, num_samples)
    waveform_t = torch.from_numpy(waveform).float().unsqueeze(0)

    return waveform_t, orig_sr


def get_waveform_duration(filepath: str) -> float:
    """
    Get the duration of a WAV file in seconds without full decode.

    Args:
        filepath: Path to the WAV file.

    Returns:
        Duration in seconds.
    """
    info = sf.info(filepath)
    return info.duration


def pad_or_truncate(waveform: torch.Tensor, max_samples: int) -> torch.Tensor:
    """
    Pad (with zeros) or truncate a waveform to a fixed length.

    Args:
        waveform: Tensor of shape (1, num_samples).
        max_samples: Target number of samples.

    Returns:
        Tensor of shape (1, max_samples).
    """
    current_len = waveform.shape[-1]

    if current_len > max_samples:
        return waveform[:, :max_samples]
    elif current_len < max_samples:
        pad_amount = max_samples - current_len
        return torch.nn.functional.pad(waveform, (0, pad_amount), mode="constant", value=0.0)
    return waveform
