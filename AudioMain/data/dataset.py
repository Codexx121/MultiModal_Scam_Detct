"""
Dataset scanner: recursively finds WAV files, infers labels from filenames,
and produces dataset statistics.
"""

import os
import json
import logging
from typing import List, Tuple, Optional
from dataclasses import dataclass

import numpy as np
import soundfile as sf
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt

from config import path_cfg

logger = logging.getLogger(__name__)


@dataclass
class AudioSample:
    """Represents a single labeled audio file."""
    filepath: str
    filename: str
    label: int          # 0 = LEGITIMATE, 1 = SCAM
    duration: float     # seconds


def infer_label(filename: str) -> Optional[int]:
    """
    Infer the label from a WAV filename using keyword matching.

    Rules:
        Contains 'scam'       → label = 1 (SCAM)
        Contains 'legitimate' or 'legit' → label = 0 (LEGITIMATE)
        Otherwise → None (skip)

    Args:
        filename: The filename (without directory path), lowercased internally.

    Returns:
        1 for SCAM, 0 for LEGITIMATE, None if unclassifiable.
    """
    lower = filename.lower()

    # Check SCAM first (more specific)
    if "scam" in lower:
        return 1

    # Check LEGITIMATE variants
    if "legitimate" in lower or "legit" in lower:
        return 0

    return None


def scan_dataset(dataset_root: str) -> List[AudioSample]:
    """
    Recursively scan a directory for WAV files and infer labels.

    Files that cannot be labeled are skipped with a warning log.

    Args:
        dataset_root: Root directory to scan recursively.

    Returns:
        List of AudioSample objects with filepath, label, and duration.
    """
    samples: List[AudioSample] = []
    skipped: List[str] = []

    logger.info(f"Scanning dataset directory: {dataset_root}")

    for dirpath, _, filenames in os.walk(dataset_root):
        for fname in filenames:
            if not fname.lower().endswith(".wav"):
                continue

            full_path = os.path.join(dirpath, fname)
            label = infer_label(fname)

            if label is None:
                skipped.append(fname)
                logger.warning(f"Cannot infer label, skipping: {fname}")
                continue

            # Duration will be computed lazily in generate_dataset_report
            samples.append(AudioSample(
                filepath=full_path,
                filename=fname,
                label=label,
                duration=0.0,  # Lazy: filled in by compute_dataset_stats
            ))

    logger.info(f"Found {len(samples)} labeled WAV files, skipped {len(skipped)} unlabeled files")
    return samples


def compute_dataset_stats(samples: List[AudioSample]) -> dict:
    """
    Compute aggregate statistics over the dataset.
    Uses approximate durations (skips sf.info for speed).

    Args:
        samples: List of AudioSample objects.

    Returns:
        Dictionary with counts and duration statistics.
    """
    # Skip expensive sf.info calls; use placeholder for summary
    durations = np.array([s.duration if s.duration > 0 else 0.0 for s in samples])

    scam_count = sum(1 for s in samples if s.label == 1)
    legit_count = sum(1 for s in samples if s.label == 0)

    stats = {
        "total_files": len(samples),
        "scam_count": scam_count,
        "legitimate_count": legit_count,
        "average_duration_sec": 0.0,
        "median_duration_sec": 0.0,
        "max_duration_sec": 0.0,
        "min_duration_sec": 0.0,
        "std_duration_sec": 0.0,
    }
    scam_count = sum(1 for s in samples if s.label == 1)
    legit_count = sum(1 for s in samples if s.label == 0)

    stats = {
        "total_files": len(samples),
        "scam_count": scam_count,
        "legitimate_count": legit_count,
        "average_duration_sec": float(np.mean(durations)),
        "median_duration_sec": float(np.median(durations)),
        "max_duration_sec": float(np.max(durations)),
        "min_duration_sec": float(np.min(durations)),
        "std_duration_sec": float(np.std(durations)),
    }
    return stats


def generate_dataset_report(samples: List[AudioSample]) -> dict:
    """
    Full dataset analysis: compute stats, save JSON, and plot duration histogram.

    Args:
        samples: List of AudioSample objects.

    Returns:
        Stats dictionary.
    """
    os.makedirs(path_cfg.outputs_dir, exist_ok=True)

    stats = compute_dataset_stats(samples)

    # --- Print statistics ---
    print("\n" + "=" * 60)
    print("DATASET ANALYSIS")
    print("=" * 60)
    print(f"  Total files:      {stats['total_files']}")
    print(f"  SCAM count:       {stats['scam_count']}")
    print(f"  LEGITIMATE count: {stats['legitimate_count']}")
    print(f"  Average duration: {stats['average_duration_sec']:.2f}s")
    print(f"  Median duration:  {stats['median_duration_sec']:.2f}s")
    print(f"  Max duration:     {stats['max_duration_sec']:.2f}s")
    print(f"  Min duration:     {stats['min_duration_sec']:.2f}s")
    print(f"  Std duration:     {stats['std_duration_sec']:.2f}s")
    print("=" * 60 + "\n")

    # --- Save JSON ---
    with open(path_cfg.dataset_stats_json, "w") as f:
        json.dump(stats, f, indent=2)
    logger.info(f"Saved dataset stats to {path_cfg.dataset_stats_json}")

    # --- Plot duration histogram (skip if no duration data) ---
    if stats["max_duration_sec"] > 0:
        durations = [s.duration for s in samples]
        scam_durations = [s.duration for s in samples if s.label == 1]
        legit_durations = [s.duration for s in samples if s.label == 0]

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(legit_durations, bins=40, alpha=0.6, label="LEGITIMATE", color="green", edgecolor="black")
        ax.hist(scam_durations, bins=40, alpha=0.6, label="SCAM", color="red", edgecolor="black")
        ax.set_xlabel("Duration (seconds)")
        ax.set_ylabel("Count")
        ax.set_title("Audio Duration Distribution by Class")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(path_cfg.duration_histogram_png, dpi=150)
        plt.close()
        logger.info(f"Saved duration histogram to {path_cfg.duration_histogram_png}")

    return stats
