"""
Upload large files to Hugging Face Hub.

Usage:
    python upload_to_huggingface.py

Prerequisites:
    pip install huggingface_hub
    huggingface-cli login   # or set HF_TOKEN env variable
"""

import os
import sys
from pathlib import Path

try:
    from huggingface_hub import HfApi, create_repo
except ImportError:
    print("Please install huggingface_hub: pip install huggingface_hub")
    sys.exit(1)

# ─── CONFIG ────────────────────────────────────────────────────────
# Change this to your Hugging Face repo name
HF_REPO_NAME = "Codex12/MultiModal_Scam_Models-Dataset"
REPO_TYPE = "model"

# Paths of large assets to upload (relative to this script's directory)
ASSETS = {
    "Audio Features": {
        "local": "AudioMain/outputs/cached_features/",
        "remote": "audio_features/",
    },
    "Detection Checkpoints": {
        "local": "DetectionMain/checkpoints/",
        "remote": "detection_checkpoints/",
    },
    "Fusion Embeddings": {
        "local": "FusionMLP/outputs/raw_embeddings.npz",
        "remote": "fusion_embeddings/raw_embeddings.npz",
    },
    "Fusion Test Embeddings": {
        "local": "FusionMLP/outputs/test_fusion.npz",
        "remote": "fusion_embeddings/test_fusion.npz",
    },
    "Fusion Train Embeddings": {
        "local": "FusionMLP/outputs/train_fusion.npz",
        "remote": "fusion_embeddings/train_fusion.npz",
    },
    "Fusion Val Embeddings": {
        "local": "FusionMLP/outputs/val_fusion.npz",
        "remote": "fusion_embeddings/val_fusion.npz",
    },
    "Test Audio Samples": {
        "local": "MultiModal_runner/Tescases/",
        "remote": "test_samples/",
    },
}

# ─── UPLOAD ─────────────────────────────────────────────────────────

def main():
    root = Path(__file__).resolve().parent
    api = HfApi()

    print(f"Creating / using repo: {HF_REPO_NAME}")
    try:
        create_repo(HF_REPO_NAME, repo_type=REPO_TYPE, exist_ok=True)
    except Exception as e:
        print(f"Warning creating repo: {e}")

    for name, info in ASSETS.items():
        local_path = root / info["local"]
        remote_path = info["remote"]

        if not local_path.exists():
            print(f"  ⚠  SKIPPING {name}: {local_path} not found")
            continue

        print(f"\n  ▶  Uploading {name}...")
        print(f"     From: {local_path}")
        print(f"     To:   {HF_REPO_NAME}/{remote_path}")

        try:
            if local_path.is_file():
                api.upload_file(
                    repo_id=HF_REPO_NAME,
                    path_or_fileobj=str(local_path),
                    path_in_repo=remote_path,
                    repo_type=REPO_TYPE,
                )
            else:
                api.upload_folder(
                    repo_id=HF_REPO_NAME,
                    folder_path=str(local_path),
                    path_in_repo=remote_path,
                    repo_type=REPO_TYPE,
                    ignore_patterns=["*.json", "*.csv"],
                )
            print(f"     ✓  Done")
        except Exception as e:
            print(f"     ✗  Error: {e}")

    print("\n✓ All uploads complete!")

    # ── Upload HF_README.md as repo card ─────────────────────────────
    hf_readme = root / "HF_README.md"
    if hf_readme.exists():
        print(f"\n  ▶  Uploading repo card (README)...")
        try:
            api.upload_file(
                repo_id=HF_REPO_NAME,
                path_or_fileobj=str(hf_readme),
                path_in_repo="README.md",
                repo_type=REPO_TYPE,
            )
            print(f"     ✓  Done")
        except Exception as e:
            print(f"     ✗  Error: {e}")

    print(f"\nNext steps:")
    print(f"  1. To download these assets later, users can run:")
    print(f"     from huggingface_hub import snapshot_download")
    print(f"     snapshot_download('{HF_REPO_NAME}', repo_type='{REPO_TYPE}')")


if __name__ == "__main__":
    main()
