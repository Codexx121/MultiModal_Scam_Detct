"""
Fusion Dataset Builder — extracts frozen text + audio embeddings from paired data.

Workflow:
    1. Load frozen MiniLM (DetectionMain) and AudioEncoder (AudioMain)
    2. Scan EdgeCallSynth dataset — WAV files with matching transcript .txt files
    3. For each valid pair:
        a. Transcript text → MiniLM.encode() → 384-D text embedding
        b. WAV → load → MFCC features → AudioEncoder → 128-D audio embedding
        c. Concatenate → 512-D fusion vector
    4. Stratified 80/10/10 split into train/val/test
    5. Save .npz files + raw embeddings for visualization

Usage:
    python fusion/build_fusion_dataset.py
"""

import os
import sys
import time
from pathlib import Path
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from sklearn.model_selection import StratifiedShuffleSplit

# ── Path setup: add DetectionMain and AudioMain to sys.path ────────────
_DETECTION_ROOT = Path("D:/ScamDetectProj/DetectionMain")
_AUDIO_ROOT = Path("D:/ScamDetectProj/AudioMain")
_FUSION_ROOT = Path("D:/ScamDetectProj/FusionMLP")
sys.path.insert(0, str(_DETECTION_ROOT))
sys.path.insert(0, str(_AUDIO_ROOT))
sys.path.insert(0, str(_FUSION_ROOT))

from fusion.config import cfg

def _log(msg): print(msg, flush=True)
def _warn(msg): print(f"[WARN] {msg}", flush=True)

def load_minilm():
    """Load frozen MiniLM model + tokenizer from DetectionMain checkpoint."""
    _log("Loading frozen MiniLM text encoder...")
    from src.inference import load_model_and_tokenizer
    model, tokenizer, device = load_model_and_tokenizer(
        model_dir=cfg.MINILM_CHECKPOINT_DIR,
    )
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    _log(f"  MiniLM loaded on {device}, params frozen.")
    return model, tokenizer, device


@torch.no_grad()
def extract_text_embedding(
    model,
    tokenizer,
    text: str,
    device: torch.device,
    max_length: int = cfg.MAX_LENGTH,
) -> np.ndarray:
    """
    Extract 384-D text embedding from a single transcript string.

    Args:
        model: ScamClassifier with .encode() method.
        tokenizer: MiniLM tokenizer.
        text: Transcript text.
        device: Torch device.
        max_length: Max token length.

    Returns:
        Numpy array of shape (384,).
    """
    encoding = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors="pt",
    )
    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    embedding = model.encode(input_ids, attention_mask)  # (1, 384)
    return embedding.squeeze(0).cpu().numpy()


# ═══════════════════════════════════════════════════════════════════════════
# Audio Embedding Extractor
# ═══════════════════════════════════════════════════════════════════════════

def load_audio_encoder():
    """Load frozen AudioEncoder from AudioMain checkpoint."""
    _log("Loading frozen AudioEncoder...")
    from training.train import load_checkpoint
    from training.utils import detect_device
    device = detect_device()
    model, info = load_checkpoint(str(cfg.AUDIO_CHECKPOINT_DIR), device)
    encoder = model.encoder
    encoder.eval()
    for param in encoder.parameters():
        param.requires_grad = False
    _log(f"  AudioEncoder loaded on {device}, params frozen "
         f"(epoch {info.get('epoch', '?')}).")
    return encoder, device


@torch.no_grad()
def extract_audio_embedding(
    encoder: torch.nn.Module,
    wav_path: str,
    device: torch.device,
) -> np.ndarray:
    """
    Extract 128-D audio embedding from a single WAV file.

    Args:
        encoder: Frozen AudioEncoder.
        wav_path: Path to WAV file.
        device: Torch device.

    Returns:
        Numpy array of shape (128,).
    """
    from data.preprocessing import load_and_preprocess
    from data.features import extract_mfcc_features

    waveform, sr = load_and_preprocess(wav_path)
    mfcc = extract_mfcc_features(waveform, sr=sr)  # (3, 40, T)

    # Add batch dim
    mfcc = mfcc.unsqueeze(0).to(device)  # (1, 3, 40, T)

    embedding = encoder(mfcc)  # (1, 128)
    return embedding.squeeze(0).cpu().numpy()


# ═══════════════════════════════════════════════════════════════════════════
# Dataset Scanning
# ═══════════════════════════════════════════════════════════════════════════

def infer_label_from_filename(filename: str) -> int:
    """0 = LEGITIMATE, 1 = SCAM."""
    lower = filename.lower()
    if "scam" in lower:
        return 1
    if "legitimate" in lower or "legit" in lower:
        return 0
    return -1  # unknown


def scan_paired_dataset(
    audio_dir: Path,
    transcript_dir: Path,
) -> list[dict]:
    """
    Scan for WAV files that have a matching transcript .txt file.

    Returns:
        List of dicts: {'filename': str, 'wav_path': str, 'txt_path': str, 'label': int}
    """
    audio_dir = Path(audio_dir)
    transcript_dir = Path(transcript_dir)

    if not audio_dir.is_dir():
        raise FileNotFoundError(f"Audio directory not found: {audio_dir}")
    if not transcript_dir.is_dir():
        raise FileNotFoundError(f"Transcript directory not found: {transcript_dir}")

    # Build index of transcript files: {stem: full_path}
    txt_index = {}
    for f in transcript_dir.glob("*.txt"):
        txt_index[f.stem] = str(f)

    print(f"  Indexed {len(txt_index)} transcript files...", flush=True)

    samples = []
    skipped_no_txt = 0
    skipped_no_label = 0

    print(f"  Scanning WAV files...", flush=True)
    wav_list = sorted(audio_dir.glob("*.wav"))
    print(f"  Found {len(wav_list)} WAV files", flush=True)

    for wav_f in wav_list:
        stem = wav_f.stem
        label = infer_label_from_filename(stem)

        if label == -1:
            skipped_no_label += 1
            continue

        if stem not in txt_index:
            skipped_no_txt += 1
            continue

        samples.append({
            "filename": stem,
            "wav_path": str(wav_f),
            "txt_path": txt_index[stem],
            "label": label,
        })

    _log(f"Found {len(samples)} paired samples "
         f"({skipped_no_txt} missing transcripts, "
         f"{skipped_no_label} unlabeled).")

    label_counts = Counter(s["label"] for s in samples)
    _log(f"  LEGITIMATE: {label_counts.get(0, 0)}")
    _log(f"  SCAM:       {label_counts.get(1, 0)}")

    return samples


# ═══════════════════════════════════════════════════════════════════════════
# Main Dataset Builder
# ═══════════════════════════════════════════════════════════════════════════

def build_fusion_dataset() -> None:
    """
    Build the complete fusion dataset: extract text + audio embeddings,
    concatenate, split, and save to .npz files.
    """
    cfg.ensure_dirs()

    # ── Sanity Check 0: Environment ────────────────────────────────────
    _set_drive_env()

    # ── Load frozen models ─────────────────────────────────────────────
    mini_model, tokenizer, text_device = load_minilm()
    audio_encoder, audio_device = load_audio_encoder()

    # ── Scan paired dataset ────────────────────────────────────────────
    print("\n" + "=" * 60, flush=True)
    print("SCANNING PAIRED DATASET", flush=True)
    print("=" * 60, flush=True)
    samples = scan_paired_dataset(
        cfg.DATASET_AUDIO_DIR,
        cfg.DATASET_TRANSCRIPT_DIR,
    )

    if len(samples) == 0:
        _log("ERROR: No paired samples found! Aborting.")
        sys.exit(1)

    # ── Sanity Check 1: shapes ─────────────────────────────────────────
    print("\n" + "-" * 40, flush=True)
    print("SANITY CHECK — First Sample", flush=True)
    print("-" * 40, flush=True)

    first = samples[0]
    text = Path(first["txt_path"]).read_text(encoding="utf-8", errors="replace")[:500]
    _log(f"  File:        {first['filename']}")
    _log(f"  Label:       {cfg.LABEL_ID2STR[first['label']]}")
    _log(f"  Text preview: {text[:100]}...")

    text_emb = extract_text_embedding(mini_model, tokenizer, text, text_device)
    audio_emb = extract_audio_embedding(audio_encoder, first["wav_path"], audio_device)
    fusion_emb = np.concatenate([text_emb, audio_emb])

    _log(f"  Text embedding shape:   {text_emb.shape}  (expected: (384,))")
    _log(f"  Audio embedding shape:  {audio_emb.shape}  (expected: (128,))")
    _log(f"  Fusion embedding shape: {fusion_emb.shape}  (expected: (512,))")

    assert text_emb.shape == (384,), f"Text shape mismatch: {text_emb.shape}"
    assert audio_emb.shape == (128,), f"Audio shape mismatch: {audio_emb.shape}"
    assert fusion_emb.shape == (512,), f"Fusion shape mismatch: {fusion_emb.shape}"
    _log("  All shapes correct.")

    # ── Extract ALL embeddings ─────────────────────────────────────────
    print("\n" + "=" * 60, flush=True)
    print("EXTRACTING EMBEDDINGS", flush=True)
    print("=" * 60, flush=True)

    all_text_embs = []
    all_audio_embs = []
    all_fusion_embs = []
    all_labels = []
    failed_count = 0

    for sample in tqdm(samples, desc="Extracting", unit="sample"):
        try:
            # Text
            txt_content = Path(sample["txt_path"]).read_text(
                encoding="utf-8", errors="replace"
            )
            text_emb = extract_text_embedding(
                mini_model, tokenizer, txt_content, text_device
            )

            # Audio
            audio_emb = extract_audio_embedding(
                audio_encoder, sample["wav_path"], audio_device
            )

            # Fusion
            fusion_emb = np.concatenate([text_emb, audio_emb])

            all_text_embs.append(text_emb)
            all_audio_embs.append(audio_emb)
            all_fusion_embs.append(fusion_emb)
            all_labels.append(sample["label"])

        except Exception as e:
            _warn(f"Failed on {sample['filename']}: {e}")
            failed_count += 1

    if failed_count > 0:
        _warn(f"Failed on {failed_count}/{len(samples)} samples.")

    # Stack into arrays
    X_text = np.stack(all_text_embs)       # (N, 384)
    X_audio = np.stack(all_audio_embs)     # (N, 128)
    X_fusion = np.stack(all_fusion_embs)   # (N, 512)
    y = np.array(all_labels)                # (N,)

    _log(f"\nTotal samples extracted: {len(all_labels)}")
    _log(f"  X_text:   {X_text.shape}")
    _log(f"  X_audio:  {X_audio.shape}")
    _log(f"  X_fusion: {X_fusion.shape}")
    _log(f"  y:        {y.shape}  (class balance: "
         f"LEGIT={np.sum(y==0)}, SCAM={np.sum(y==1)})")

    # ── Stratified Split ───────────────────────────────────────────────
    print("\n" + "=" * 60, flush=True)
    print("SPLITTING DATASET (Stratified 80/10/10)", flush=True)
    print("=" * 60, flush=True)

    indices = np.arange(len(y))
    test_ratio = 1.0 - cfg.TRAIN_SPLIT - cfg.VAL_SPLIT

    # First split: train vs (val+test)
    sss1 = StratifiedShuffleSplit(
        n_splits=1,
        test_size=cfg.VAL_SPLIT + test_ratio,
        random_state=cfg.RANDOM_SEED,
    )
    train_idx, temp_idx = next(sss1.split(indices, y))

    # Second split: val vs test
    val_rel = cfg.VAL_SPLIT / (cfg.VAL_SPLIT + test_ratio)
    sss2 = StratifiedShuffleSplit(
        n_splits=1,
        test_size=1.0 - val_rel,
        random_state=cfg.RANDOM_SEED,
    )
    temp_y = y[temp_idx]
    val_idx_rel, test_idx_rel = next(sss2.split(temp_idx, temp_y))

    val_idx = temp_idx[val_idx_rel]
    test_idx = temp_idx[test_idx_rel]

    _log(f"  Train: {len(train_idx)}  "
         f"(L={np.sum(y[train_idx]==0)}, S={np.sum(y[train_idx]==1)})")
    _log(f"  Val:   {len(val_idx)}  "
         f"(L={np.sum(y[val_idx]==0)}, S={np.sum(y[val_idx]==1)})")
    _log(f"  Test:  {len(test_idx)}  "
         f"(L={np.sum(y[test_idx]==0)}, S={np.sum(y[test_idx]==1)})")

    # ── Save .npz files ────────────────────────────────────────────────
    print("\n" + "=" * 60, flush=True)
    print("SAVING NPZ FILES", flush=True)
    print("=" * 60, flush=True)

    for split_name, idx in [
        ("train", train_idx), ("val", val_idx), ("test", test_idx)
    ]:
        npz_path = cfg.OUTPUTS_DIR / f"{split_name}_fusion.npz"
        np.savez_compressed(
            npz_path,
            X=X_fusion[idx],
            y=y[idx],
        )
        _log(f"  Saved {npz_path} — X: {X_fusion[idx].shape}, y: {y[idx].shape}")

    # ── Save raw embeddings for visualization ──────────────────────────
    np.savez_compressed(
        cfg.OUTPUTS_DIR / "raw_embeddings.npz",
        text=X_text,
        audio=X_audio,
        fusion=X_fusion,
        y=y,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
    )
    _log(f"  Saved raw embeddings to {cfg.OUTPUTS_DIR / 'raw_embeddings.npz'}")

    # ── Final Summary ──────────────────────────────────────────────────
    print("\n" + "=" * 60, flush=True)
    print("DATASET BUILD COMPLETE", flush=True)
    print("=" * 60, flush=True)
    _log(f"  Total paired samples: {len(samples)}")
    _log(f"  Successfully extracted: {len(all_labels)}")
    _log(f"  Failed: {failed_count}")
    _log(f"  Outputs: {cfg.OUTPUTS_DIR}")
    _log(f"  Files:")
    for f in sorted(cfg.OUTPUTS_DIR.glob("*_fusion.npz")):
        _log(f"    {f.name}")
    _log(f"    raw_embeddings.npz")


# ═══════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════

def _set_drive_env():
    """Ensure all HF/PyTorch cache paths use D: drive."""
    os.environ.setdefault("HF_HOME", "D:/Temp/huggingface_cache")
    os.environ.setdefault("TORCH_HOME", "D:/Temp/torch_cache")
    os.environ.setdefault("TMP", "D:/Temp")
    os.environ.setdefault("TEMP", "D:/Temp")
    os.makedirs("D:/Temp", exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════════
# Entry Point
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60, flush=True)
    print("FUSION DATASET BUILDER — Starting", flush=True)
    print("=" * 60, flush=True)
    t_start = time.time()
    build_fusion_dataset()
    elapsed = time.time() - t_start
    print(f"\nTotal time: {elapsed/60:.1f} min", flush=True)
