# MultiModal Scam Call Detection

A multi-modal system that detects scam phone calls by analyzing **both audio and text** using a fusion of deep learning models.

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                    Input: WAV Audio File                        │
└──────────────────────────┬──────────────────────────────────────┘
                           │
              ┌────────────┴────────────┐
              ▼                         ▼
     ┌─────────────────┐     ┌──────────────────────┐
     │   Audio Encoder  │     │  Vosk ASR (Speech     │
     │   (Conv2D CNN)   │     │   → Text)             │
     │   128-D vector   │     └──────────┬───────────┘
     └────────┬────────┘                │
              │               ┌─────────┴─────────┐
              │               │  MiniLM Classifier  │
              │               │  (Transformer)      │
              │               │   384-D vector      │
              │               └─────────┬─────────┘
              │                         │
              └──────────┬──────────────┘
                         ▼
              ┌─────────────────────┐
              │    Fusion MLP       │
              │  (512 → 256 → 64 → 2)│
              └──────────┬──────────┘
                         ▼
              ┌─────────────────────┐
              │   SCAM / LEGITIMATE  │
              │   + Confidence       │
              └─────────────────────┘
```

## Project Structure

### 1. `AudioMain/` — Audio Feature Extraction & Training

Trains a **Conv2D CNN audio encoder** that converts raw audio into 128-D embedding vectors.

| File | Purpose |
|------|---------|
| `main.py` | CLI entry point (train, infer, extract, export) |
| `config.py` | Audio preprocessing & model hyperparameters |
| `data/preprocessing.py` | Load WAV, normalize, augment (noise/pitch) |
| `data/features.py` | Extract MFCC, Delta, Delta-Delta (3-channel) |
| `data/dataset.py` | PyTorch Dataset for audio files |
| `models/audio_encoder.py` | Conv2D CNN → 128-D embeddings |
| `models/audio_classifier.py` | Classification head on embeddings |
| `training/train.py` | Training loop, checkpointing |
| `training/metrics.py` | Accuracy, precision, recall, F1 |
| `inference/audio_inference.py` | Single-file inference |
| `inference/batch_audio_inference.py` | Batch folder inference |
| `inference/extract_audio_embeddings.py` | Extract embeddings for fusion |
| `export/export_audio_onnx.py` | Export to ONNX format |
| `export/export_audio_torchscript.py` | Export to TorchScript |
| `test_inference.py` | Quick inference test |
| `validate.py` | Validation loop |

### 2. `DetectionMain/` — Text Classification (MiniLM)

Fine-tunes **`sentence-transformers/all-MiniLM-L6-v2`** on call transcripts to classify text as scam or legitimate (384-D embeddings).

| File | Purpose |
|------|---------|
| `src/train.py` | Training pipeline with token analysis |
| `src/model.py` | MiniLM + classification head |
| `src/dataset.py` | PyTorch Dataset, token analysis |
| `src/inference.py` | Single / batch inference |
| `src/config.py` | Central configuration |
| `src/evaluate.py` | Evaluation & metrics |
| `src/export_onnx.py` | Export to ONNX |
| `src/export_torchscript.py` | Export to TorchScript |
| `src/extract_embeddings.py` | Extract text embeddings for fusion |
| `src/gen_hard_negatives.py` | Generate hard negatives via Groq API |
| `src/generate_hard_negatives.py` | Generate hard negatives via OpenRouter |
| `src/diagnose.py` | Model diagnosis |
| `src/retrain.py` | Retrain with hard negatives |
| `src/batch_inference.py` | Batch inference |
| `src/prepare_dataset.py` | Dataset preparation |
| `src/finalize.py` | Finalize pipeline |
| `run_training.ps1` | PowerShell training launcher |
| `Transcript/legitimate/` | Legitimate call transcripts |
| `Transcript/scam/` | Scam call transcripts |
| `hard_negatives/` | Hard negative examples for retraining |

### 3. `FusionMLP/` — Audio + Text Fusion

Trains a **small MLP** that fuses the 128-D audio embedding + 384-D text embedding into a final 512 → 256 → 64 → 2 classifier.

| File | Purpose |
|------|---------|
| `fusion/train_fusion.py` | Fusion training pipeline |
| `fusion/build_fusion_dataset.py` | Extract & pair audio + text embeddings |
| `fusion/fusion_model.py` | MLP fusion architecture |
| `fusion/config.py` | Fusion configuration |
| `fusion/visualize.py` | PCA/t-SNE visualizations |

### 4. `MultiModal_runner/` — Runtime Inference

**Production-ready runtime** that loads all three trained models and runs end-to-end inference on WAV files. Uses Vosk ASR for real-time speech-to-text.

| File | Purpose |
|------|---------|
| `main.py` | CLI entry point |
| `config.py` | Runtime configuration (model paths) |
| `model_loader.py` | Loads all 3 models from checkpoints |
| `fusion_inference.py` | Runs full multi-modal pipeline |
| `stream_detector.py` | Real-time streaming detection |
| `vosk_asr.py` | Vosk ASR integration |

---

## Setup

### Prerequisites

- Python 3.8+ (3.11 recommended)
- CUDA-capable GPU (optional, falls back to CPU)
- Git

### Installation

```bash
# 1. Clone the repository (code only)
git clone https://github.com/Codexx121/MultiModal_Scam_Detct.git
cd MultiModal_Scam_Detct

# 2. Create virtual environments & install dependencies
python -m venv AudioMain/.venv
AudioMain/.venv/Scripts/activate
pip install -r AudioMain/requirements.txt
deactivate

python -m venv DetectionMain/.venv
DetectionMain/.venv/Scripts/activate
pip install -r DetectionMain/requirements.txt
deactivate

# 3. Download trained models and data from Hugging Face
pip install huggingface_hub
python download_assets.py
```

### Downloading Large Assets

Trained models, cached features, and test audio are hosted on Hugging Face:

**Repo**: [Codex12/MultiModal_Scam_Models-Dataset](https://huggingface.co/Codex12/MultiModal_Scam_Models-Dataset)

```python
from huggingface_hub import snapshot_download
snapshot_download("Codex12/MultiModal_Scam_Models-Dataset", repo_type="model")
```

Or use the included script:

```bash
python download_assets.py
```

This downloads:
| Asset | Size | Destination |
|-------|------|-------------|
| Audio features (cached MFCCs) | ~3.3 GB | `AudioMain/outputs/cached_features/` |
| Detection checkpoints (MiniLM) | ~1.1 GB | `DetectionMain/checkpoints/` |
| Fusion embeddings | ~14 MB | `FusionMLP/outputs/` |
| Test audio samples | ~22 MB | `MultiModal_runner/Tescases/` |

---

## Usage

### End-to-End Inference (Recommended)

```bash
cd MultiModal_runner
python main.py --audio sample.wav
python main.py --audio call.wav --threshold 0.8
```

### Train Audio Encoder

```bash
cd AudioMain
python main.py
```

### Train Text Classifier

```bash
cd DetectionMain
python -m src.train
```

### Train Fusion Model

```bash
cd FusionMLP
python -m fusion.train_fusion
```

---

## What's on GitHub vs Hugging Face

| Platform | Repository | Contents |
|----------|-----------|----------|
| **GitHub** | [Codexx121/MultiModal_Scam_Detct](https://github.com/Codexx121/MultiModal_Scam_Detct) | Source code, configs, transcripts, CSV datasets |
| **Hugging Face** | [Codex12/MultiModal_Scam_Models-Dataset](https://huggingface.co/Codex12/MultiModal_Scam_Models-Dataset) | Trained model checkpoints, cached features, embeddings, test audio |

### Why split?

- **GitHub** has file size limits and is designed for code
- **Hugging Face** is built for large ML assets (model weights, datasets)
- The `.gitignore` prevents large files from being accidentally committed to GitHub

---

## Requirements

- `AudioMain/requirements.txt` — torch, librosa, numpy, scikit-learn, onnx, tqdm
- `DetectionMain/requirements.txt` — transformers, torch, sentence-transformers, datasets, onnx, tqdm
- `MultiModal_runner/requirements.txt` — torch, transformers, vosk, soundfile, numpy

---

## License

MIT
