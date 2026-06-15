"""
Stream Detector — sliding-window scam detection processor.

Processes WAV files with overlapping sliding windows:
  - 5-second windows with 50% overlap
  - Per window: ASR → text embedding → audio embedding → fusion → probability
  - Rolling risk score over last 6 windows
  - Alert when running risk > 0.75

Output per window:
  Window Number | Time Range | Transcript | Scam Prob | Legit Prob | Running Risk | Alert
"""

import logging
import time
from typing import List, Optional, Iterator, Tuple

import soundfile as sf
import numpy as np
import torch

from config import cfg
from fusion_inference import (
    WindowResult,
    run_window_inference,
    compute_running_risk,
)
from vosk_asr import transcribe_wav_chunk, get_vosk

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# Window Generator
# ═══════════════════════════════════════════════════════════════════════════════

def generate_windows(
    total_duration_sec: float,
    window_sec: float = None,
    overlap: float = None,
) -> Iterator[Tuple[int, float, float]]:
    """
    Generate (window_num, start_sec, end_sec) tuples for a sliding window.

    Args:
        total_duration_sec: Total audio duration in seconds.
        window_sec: Window size in seconds (default: cfg.WINDOW_DURATION_SEC).
        overlap: Overlap fraction 0.0–1.0 (default: cfg.WINDOW_OVERLAP).

    Yields:
        (window_num, start_sec, end_sec).
    """
    if window_sec is None:
        window_sec = cfg.WINDOW_DURATION_SEC
    if overlap is None:
        overlap = cfg.WINDOW_OVERLAP

    step = window_sec * (1.0 - overlap)
    window_num = 1
    start = 0.0

    while start < total_duration_sec:
        end = min(start + window_sec, total_duration_sec)
        yield (window_num, start, end)

        if end >= total_duration_sec:
            break

        window_num += 1
        start += step


# ═══════════════════════════════════════════════════════════════════════════════
# Main Stream Detector
# ═══════════════════════════════════════════════════════════════════════════════

class ScamStreamDetector:
    """
    Processes audio using sliding windows and detects scam patterns.

    Usage:
        detector = ScamStreamDetector(models...)
        results = detector.process_file("call.wav")
        for r in results:
            print(r)
    """

    def __init__(
        self,
        text_model,
        tokenizer,
        audio_encoder,
        fusion_model,
        device: torch.device,
        window_sec: float = None,
        overlap: float = None,
        risk_window_size: int = None,
        risk_threshold: float = None,
    ):
        """
        Initialize the detector with pre-loaded models.

        Args:
            text_model: MiniLM ScamClassifier.
            tokenizer: MiniLM tokenizer.
            audio_encoder: Trained AudioEncoder.
            fusion_model: Trained FusionMLP.
            device: Torch device.
            window_sec: Window duration (default: cfg.WINDOW_DURATION_SEC).
            overlap: Overlap fraction (default: cfg.WINDOW_OVERLAP).
            risk_window_size: Number of windows for rolling risk (default: cfg.RISK_WINDOW_SIZE).
            risk_threshold: Alert threshold (default: cfg.RISK_THRESHOLD).
        """
        self.text_model = text_model
        self.tokenizer = tokenizer
        self.audio_encoder = audio_encoder
        self.fusion_model = fusion_model
        self.device = device

        self.window_sec = window_sec or cfg.WINDOW_DURATION_SEC
        self.overlap = overlap or cfg.WINDOW_OVERLAP
        self.risk_window_size = risk_window_size or cfg.RISK_WINDOW_SIZE
        self.risk_threshold = risk_threshold or cfg.RISK_THRESHOLD

        # Vosk model (loaded once)
        self.vosk_model = get_vosk()

    def process_file(self, wav_path: str) -> List[WindowResult]:
        """
        Process a complete WAV file with sliding windows.

        Args:
            wav_path: Path to the WAV file.

        Returns:
            List of WindowResult objects, one per window.
        """
        # Get total duration
        info = sf.info(wav_path)
        total_duration = info.duration
        logger.info(
            f"Processing: {wav_path}\n"
            f"  Duration: {total_duration:.2f}s, "
            f"SR: {info.samplerate} Hz, "
            f"Channels: {info.channels}"
        )

        total_windows = int(
            total_duration / (self.window_sec * (1.0 - self.overlap))
        )
        logger.info(
            f"  Window: {self.window_sec}s, "
            f"Overlap: {self.overlap:.0%}, "
            f"~{total_windows} windows"
        )

        results: List[WindowResult] = []
        scam_probs: List[float] = []

        start_time = time.perf_counter()

        for window_num, start_sec, end_sec in generate_windows(
            total_duration, self.window_sec, self.overlap
        ):
            window_start = time.perf_counter()

            # ── ASR Transcription ──────────────────────────────────────
            transcript = transcribe_wav_chunk(
                wav_path,
                start_sec,
                end_sec,
                vosk_model=self.vosk_model,
            )

            # ── Multimodal Fusion Inference ────────────────────────────
            scam_prob, legit_prob = run_window_inference(
                wav_path,
                start_sec,
                end_sec,
                transcript,
                self.text_model,
                self.tokenizer,
                self.audio_encoder,
                self.fusion_model,
                self.device,
            )

            # ── Rolling Risk ───────────────────────────────────────────
            scam_probs.append(scam_prob)
            running_risk = compute_running_risk(
                scam_probs, self.risk_window_size
            )
            alert = running_risk > self.risk_threshold

            # ── Store Result ───────────────────────────────────────────
            result = WindowResult(
                window_num=window_num,
                start_sec=round(start_sec, 1),
                end_sec=round(end_sec, 1),
                transcript=transcript,
                scam_prob=round(scam_prob, 4),
                legit_prob=round(legit_prob, 4),
                running_risk=round(running_risk, 4),
                alert=alert,
            )
            results.append(result)

            # ── Print per-window ──────────────────────────────────────
            self._print_window(result, time.perf_counter() - window_start)

        total_time = time.perf_counter() - start_time
        logger.info(
            f"Processing complete: {len(results)} windows in {total_time:.2f}s "
            f"({total_time/len(results):.2f}s/window)"
        )

        return results

    def process_file_batch(self, wav_path: str) -> List[WindowResult]:
        """
        Process a WAV file with batched audio features for efficiency.

        First transcribes all windows, then runs all audio embeddings
        and fusion in a single batch pass.

        Args:
            wav_path: Path to the WAV file.

        Returns:
            List of WindowResult objects.
        """
        info = sf.info(wav_path)
        total_duration = info.duration

        windows = list(
            generate_windows(total_duration, self.window_sec, self.overlap)
        )

        logger.info(
            f"Batch processing: {wav_path}\n"
            f"  Duration: {total_duration:.2f}s, {len(windows)} windows"
        )

        results = []
        scam_probs = []

        # Collect all windows first
        window_data = []
        for window_num, start_sec, end_sec in windows:
            transcript = transcribe_wav_chunk(
                wav_path, start_sec, end_sec, vosk_model=self.vosk_model
            )
            window_data.append((window_num, start_sec, end_sec, transcript))

        # Batch inference for audio embeddings and fusion
        from fusion_inference import (
            get_text_embedding,
            get_audio_embedding,
        )

        for window_num, start_sec, end_sec, transcript in window_data:
            with torch.no_grad():
                text_emb = get_text_embedding(
                    transcript, self.text_model, self.tokenizer, self.device
                )
                audio_emb = get_audio_embedding(
                    wav_path, start_sec, end_sec, self.audio_encoder, self.device
                )
                fusion_vec = torch.cat([text_emb, audio_emb], dim=1)
                logits = self.fusion_model(fusion_vec)
                probs = torch.softmax(logits, dim=1).squeeze(0)

            scam_prob = float(probs[1].cpu())
            legit_prob = float(probs[0].cpu())

            scam_probs.append(scam_prob)
            running_risk = compute_running_risk(scam_probs, self.risk_window_size)
            alert = running_risk > self.risk_threshold

            result = WindowResult(
                window_num=window_num,
                start_sec=round(start_sec, 1),
                end_sec=round(end_sec, 1),
                transcript=transcript,
                scam_prob=round(scam_prob, 4),
                legit_prob=round(legit_prob, 4),
                running_risk=round(running_risk, 4),
                alert=alert,
            )
            results.append(result)
            self._print_window(result)

        return results

    @staticmethod
    def _print_window(result: WindowResult, elapsed: float = None) -> None:
        """Print a single window result in the specified format."""
        header = f"Window {result.window_num}"
        if elapsed is not None:
            header += f"  ({elapsed:.2f}s)"

        print(f"\n{'─' * 55}")
        print(f"  {header}")
        print(f"  Time:          {result.start_sec:.1f} - {result.end_sec:.1f} sec")
        print(f"  Transcript:    \"{result.transcript}\"" if result.transcript else
              f"  Transcript:    (no speech detected)")
        print(f"  Scam:          {result.scam_prob:.4f}")
        print(f"  Legitimate:    {result.legit_prob:.4f}")
        print(f"  Running Risk:  {result.running_risk:.4f}")

        if result.alert:
            print(f"  ⚠️  ALERT:       POSSIBLE SCAM")


# ═══════════════════════════════════════════════════════════════════════════════
# Summary Reporter
# ═══════════════════════════════════════════════════════════════════════════════

def print_summary(results: List[WindowResult], threshold: float = None) -> None:
    """
    Print a final summary after processing all windows.

    Args:
        results: List of all WindowResult objects.
        threshold: Alert threshold (default: cfg.RISK_THRESHOLD).
    """
    if threshold is None:
        threshold = cfg.RISK_THRESHOLD

    if not results:
        print("\nNo results to summarize.")
        return

    n_windows = len(results)
    n_alerts = sum(1 for r in results if r.alert)
    scam_probs = [r.scam_prob for r in results]
    running_risks = [r.running_risk for r in results]

    avg_scam = np.mean(scam_probs)
    max_scam = np.max(scam_probs)
    max_risk = np.max(running_risks)
    has_transcript = sum(1 for r in results if r.transcript)

    print(f"\n{'═' * 55}")
    print(f"  PROCESSING SUMMARY")
    print(f"{'═' * 55}")
    print(f"  Total Windows:      {n_windows}")
    print(f"  Windows w/ Speech:  {has_transcript}")
    print(f"  Avg Scam Prob:      {avg_scam:.4f}")
    print(f"  Max Scam Prob:      {max_scam:.4f}")
    print(f"  Max Running Risk:   {max_risk:.4f}")
    print(f"  Alert Threshold:    {threshold}")
    print(f"  Alerts Triggered:   {n_alerts}")

    # Final verdict
    if max_risk > threshold:
        print(f"\n  🔴 FINAL VERDICT: LIKELY SCAM CALL")
        print(f"     (Running risk exceeded {threshold} threshold)")
    elif avg_scam > 0.5:
        print(f"\n  🟡 FINAL VERDICT: SUSPICIOUS")
        print(f"     (Average scam probability > 0.5)")
    else:
        print(f"\n  🟢 FINAL VERDICT: LIKELY LEGITIMATE")

    print(f"{'═' * 55}\n")
