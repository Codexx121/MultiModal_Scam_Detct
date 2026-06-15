# ScamDetect MultiModal Runtime

## 🚀 One-Command Run
```bash
python main.py --audio path/to/call.wav
```

## 📁 Structure
```
MultiModal_runner/
├── config.py              # Central config (paths, thresholds, params)
├── model_loader.py        # Loads MiniLM + AudioEncoder + FusionMLP once
├── vosk_asr.py            # Vosk speech-to-text wrapper
├── fusion_inference.py    # Per-window multimodal fusion pipeline
├── stream_detector.py     # Sliding window processor + rolling risk
├── main.py                # CLI entry point
├── requirements.txt       # Python dependencies
├── Tescases/              # Test WAV files
│   ├── NotScam (4).wav
│   ├── NotScam (5).wav
│   ├── Scam (4).wav
│   └── Scam (5).wav
└── README.md
```

## 🧠 Architecture
```
WAV File → [Sliding Windows: 5s, 50% overlap]
  Per Window:
    1. Vosk ASR → transcript
    2. MiniLM → 384-D text embedding
    3. AudioEncoder → 128-D audio embedding
    4. Concat → 512-D fusion vector
    5. FusionMLP → [scam, legit] probabilities
  → Rolling Risk (mean last 6 windows)
  → ALERT if > 0.75 threshold
```

## 📋 CLI Options
| Flag | Default | Description |
|------|---------|-------------|
| `--audio` | (required) | Path to .wav file |
| `--threshold` | 0.75 | Alert threshold |
| `--window` | 5.0 | Window duration (sec) |
| `--overlap` | 0.5 | Overlap fraction |
| `--risk-window` | 6 | Windows for rolling risk |
| `--batch` | false | Batch processing mode |
| `--verbose` | false | Debug logging |

## 📦 Dependencies
All in `requirements.txt`. Use the project venv.
