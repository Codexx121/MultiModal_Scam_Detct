"""Quick import validation script."""
import sys
sys.path.insert(0, r'd:\ScamDetectProj\AudioMain')

from config import audio_cfg, model_cfg, path_cfg
print('config OK')

from data.dataset import scan_dataset, infer_label, generate_dataset_report
print('dataset OK')

from data.preprocessing import load_and_preprocess, pad_or_truncate
print('preprocessing OK')

from data.features import extract_mfcc_features, extract_features_from_file
print('features OK')

from models.audio_encoder import AudioEncoder
print('encoder OK')

from models.audio_classifier import AudioClassifier
print('classifier OK')

from training.utils import detect_device, get_precision_dtype, print_device_info
print('utils OK')

from training.metrics import compute_metrics, print_classification_report
print('metrics OK')

# Test encoder forward pass
import torch
encoder = AudioEncoder()
dummy = torch.randn(2, 3, 40, 100)
out = encoder(dummy)
print(f"Encoder: input {dummy.shape} → output {out.shape}")
assert out.shape == (2, 128), f"Expected (2, 128), got {out.shape}"

# Test classifier
classifier = AudioClassifier()
logits = classifier(dummy)
print(f"Classifier: input {dummy.shape} → output {logits.shape}")
assert logits.shape == (2, 2), f"Expected (2, 2), got {logits.shape}"

# Test label inference
assert infer_label("scam_001.wav") == 1
assert infer_label("legitimate_001.wav") == 0
assert infer_label("legit_003.wav") == 0
assert infer_label("call_100_scam.wav") == 1
assert infer_label("unknown_file.wav") is None
print('label inference OK')

# Print device info
print_device_info()

print('\nALL VALIDATIONS PASSED')
