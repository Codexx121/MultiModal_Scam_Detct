"""
Vosk ASR Wrapper — speech-to-text transcription using Vosk.

Loads the model ONCE at startup. Never reloads per window.
Uses vosk-model-small-en-us-0.15 for efficiency (mobile-friendly).

If the model is not found locally, provides instructions for download.
"""

import logging
import json
import wave
import os
from pathlib import Path
from typing import Optional
import subprocess
import sys

from config import cfg

logger = logging.getLogger(__name__)

# ── Module-level cache ──────────────────────────────────────────────────────
_vosk_model = None
_loaded = False


def _find_vosk_model() -> Optional[Path]:
    """Find the Vosk model directory. Returns Path if found, None otherwise."""
    # Primary location
    if cfg.VOSK_MODEL_DIR.exists():
        # Check it has the expected subdirectory structure
        if (cfg.VOSK_MODEL_DIR / "am" / "final.mdl").exists():
            return cfg.VOSK_MODEL_DIR
        # Some vosk models are flat; check for final.mdl at any depth
        for root, dirs, files in os.walk(cfg.VOSK_MODEL_DIR):
            if "final.mdl" in files:
                return Path(root)

    # Check for any vosk-model directory in D:/ScamDetectProj/
    scam_dir = Path("D:/ScamDetectProj")
    for candidate in scam_dir.glob("vosk-model*"):
        if candidate.is_dir():
            for root, dirs, files in os.walk(candidate):
                if "final.mdl" in files:
                    return Path(root)

    return None


def download_vosk_model() -> bool:
    """
    Attempt to download the Vosk small English model.

    Returns True if download succeeded, False otherwise.
    """
    import urllib.request
    import zipfile
    import shutil

    model_dir = cfg.VOSK_MODEL_DIR
    zip_path = Path("D:/Temp/vosk-model.zip")

    if model_dir.exists():
        logger.info(f"Vosk model already exists at {model_dir}")
        return True

    logger.info(
        f"Vosk model not found. Downloading vosk-model-small-en-us-0.15 "
        f"(~{cfg.VOSK_MODEL_ZIP_SIZE_MB} MB)..."
    )

    try:
        os.makedirs("D:/Temp", exist_ok=True)

        # Download
        logger.info(f"  Downloading from {cfg.VOSK_MODEL_URL}")
        urllib.request.urlretrieve(cfg.VOSK_MODEL_URL, str(zip_path))

        # Extract
        logger.info(f"  Extracting to {model_dir.parent}")
        with zipfile.ZipFile(str(zip_path), "r") as zf:
            zf.extractall(str(model_dir.parent))

        # Cleanup
        zip_path.unlink(missing_ok=True)

        # Verify
        if _find_vosk_model() is None:
            logger.error("Download succeeded but model structure is unexpected.")
            return False

        logger.info(f"  Vosk model ready at {model_dir}")
        return True

    except Exception as e:
        logger.error(f"Failed to download Vosk model: {e}")
        if zip_path.exists():
            zip_path.unlink(missing_ok=True)
        return False


def load_vosk_model() -> object:
    """
    Load the Vosk model once. Returns cached instance on subsequent calls.

    Returns:
        vosk.Model instance ready for recognition.
    """
    global _vosk_model, _loaded

    if _loaded and _vosk_model is not None:
        return _vosk_model

    # Find model
    model_path = _find_vosk_model()

    if model_path is None:
        logger.warning(
            "Vosk model not found locally. Attempting auto-download...\n"
            "  (To manually install: download vosk-model-small-en-us-0.15.zip\n"
            f"   and extract to {cfg.VOSK_MODEL_DIR.parent})"
        )
        success = download_vosk_model()
        if not success:
            raise RuntimeError(
                "Vosk model is required for ASR transcription.\n"
                f"Please download vosk-model-small-en-us-0.15 from:\n"
                f"  {cfg.VOSK_MODEL_URL}\n"
                f"and extract to: {cfg.VOSK_MODEL_DIR}"
            )
        model_path = _find_vosk_model()
        if model_path is None:
            raise RuntimeError("Vosk model download succeeded but still can't find it.")

    # Load
    logger.info(f"Loading Vosk model from {model_path}...")
    import vosk
    _vosk_model = vosk.Model(str(model_path))
    _loaded = True
    logger.info("Vosk model loaded successfully.")

    return _vosk_model


def transcribe_audio_chunk(
    audio_data: bytes,
    sample_rate: int = 16000,
    vosk_model: object = None,
) -> str:
    """
    Transcribe a raw PCM audio chunk using Vosk.

    Args:
        audio_data: Raw PCM 16-bit mono audio bytes.
        sample_rate: Sample rate of the audio (Vosk expects 16000 Hz).
        vosk_model: Pre-loaded Vosk model (uses cached if None).

    Returns:
        Transcribed text string (empty if no speech detected).
    """
    import vosk

    if vosk_model is None:
        vosk_model = load_vosk_model()

    recognizer = vosk.KaldiRecognizer(vosk_model, float(sample_rate))
    recognizer.SetWords(False)  # Don't need word-level timestamps

    # Process the chunk
    if isinstance(audio_data, bytes):
        recognizer.AcceptWaveform(audio_data)
    else:
        raise TypeError(f"Expected bytes, got {type(audio_data)}")

    # Get final result
    result = json.loads(recognizer.FinalResult())
    text = result.get("text", "").strip()

    return text


def wav_to_pcm_bytes(wav_path: str, start_sec: float, end_sec: float) -> bytes:
    """
    Extract a chunk of a WAV file as raw PCM 16-bit mono bytes.

    Uses soundfile for reliable reading, then resamples to 16kHz mono
    for Vosk compatibility.

    Args:
        wav_path: Path to the WAV file.
        start_sec: Start time in seconds.
        end_sec: End time in seconds.

    Returns:
        Raw PCM 16-bit mono bytes at 16000 Hz sample rate.
    """
    import soundfile as sf
    import numpy as np

    # Read the file
    info = sf.info(wav_path)

    # Calculate frame offsets
    start_frame = int(start_sec * info.samplerate)
    end_frame = int(end_sec * info.samplerate)
    end_frame = min(end_frame, info.frames)

    # Read chunk
    waveform, sr = sf.read(
        wav_path,
        start=start_frame,
        stop=end_frame,
        dtype="float32",
    )

    # Convert to mono if needed
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)

    # Resample to 16kHz for Vosk (using linear interpolation for simplicity)
    if sr != 16000:
        import librosa
        waveform = librosa.resample(
            waveform, orig_sr=sr, target_sr=16000
        )

    # Convert to 16-bit PCM
    waveform = np.clip(waveform * 32767, -32768, 32767).astype(np.int16)

    return waveform.tobytes()


def transcribe_wav_chunk(
    wav_path: str,
    start_sec: float,
    end_sec: float,
    vosk_model: object = None,
) -> str:
    """
    Transcribe a time-range of a WAV file using Vosk.

    Args:
        wav_path: Path to the WAV file.
        start_sec: Start time in seconds.
        end_sec: End time in seconds.
        vosk_model: Pre-loaded Vosk model (uses cached if None).

    Returns:
        Transcribed text string.
    """
    if vosk_model is None:
        vosk_model = load_vosk_model()

    pcm_bytes = wav_to_pcm_bytes(wav_path, start_sec, end_sec)
    return transcribe_audio_chunk(pcm_bytes, sample_rate=16000, vosk_model=vosk_model)


# ═══════════════════════════════════════════════════════════════════════════════
# Module-level convenience
# ═══════════════════════════════════════════════════════════════════════════════

_vosk_instance: Optional[object] = None


def get_vosk() -> object:
    """Get or create the global Vosk model instance."""
    global _vosk_instance
    if _vosk_instance is None:
        _vosk_instance = load_vosk_model()
    return _vosk_instance
