"""
Download large assets from Hugging Face Hub.

Usage:
    python download_assets.py

Prerequisites:
    pip install huggingface_hub
"""

import sys
from pathlib import Path

try:
    from huggingface_hub import snapshot_download, hf_hub_download
except ImportError:
    print("Please install huggingface_hub: pip install huggingface_hub")
    sys.exit(1)

# ─── CONFIG ────────────────────────────────────────────────────────
# Change this to match your Hugging Face repo
HF_REPO_NAME = "Codex12/MultiModal_Scam_Models-Dataset"
REPO_TYPE = "model"

# Map remote folders -> local destinations
ASSETS = {
    "audio_features": "AudioMain/outputs/cached_features",
    "detection_checkpoints": "DetectionMain/checkpoints",
    "fusion_embeddings/raw_embeddings.npz": "FusionMLP/outputs/raw_embeddings.npz",
    "fusion_embeddings/test_fusion.npz": "FusionMLP/outputs/test_fusion.npz",
    "fusion_embeddings/train_fusion.npz": "FusionMLP/outputs/train_fusion.npz",
    "fusion_embeddings/val_fusion.npz": "FusionMLP/outputs/val_fusion.npz",
}


def main():
    root = Path(__file__).resolve().parent

    print(f"Downloading assets from {HF_REPO_NAME}...\n")

    # Download folders
    for remote, local in ASSETS.items():
        local_path = root / local
        local_path.parent.mkdir(parents=True, exist_ok=True)

        print(f"  ▶  {remote}")
        try:
            if not Path(remote).suffix:  # folder
                snapshot_download(
                    repo_id=HF_REPO_NAME,
                    repo_type=REPO_TYPE,
                    allow_patterns=f"{remote}/*",
                    local_dir=str(root),
                    local_dir_use_symlinks=False,
                )
            else:  # single file
                hf_hub_download(
                    repo_id=HF_REPO_NAME,
                    repo_type=REPO_TYPE,
                    filename=remote,
                    local_dir=str(root),
                    local_dir_use_symlinks=False,
                )
            print(f"     → {local_path}")
        except Exception as e:
            print(f"     ✗  Error: {e}")

    print("\n✓ All downloads complete!")


if __name__ == "__main__":
    main()
