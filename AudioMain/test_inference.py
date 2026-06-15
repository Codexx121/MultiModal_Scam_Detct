"""Quick inference test for the trained audio scam classifier."""
import sys, os, time
sys.path.insert(0, r"D:\ScamDetectProj\AudioMain")

import torch
import torch.nn.functional as F

from training.train import load_checkpoint
from training.utils import detect_device

device = detect_device()
model, info = load_checkpoint("checkpoints/audio_best_model", device)
model.eval()
best_epoch = info["epoch"]
best_f1 = info["best_metric"]
print("Model epoch %d, F1: %.4f" % (best_epoch, best_f1))

from data.preprocessing import load_and_preprocess
from data.features import extract_mfcc_features

tests = [
    ("scam_02223.wav", "SCAM"),
    ("legitimate_00103.wav", "LEGITIMATE"),
]

for fname, expected in tests:
    fp = os.path.join(
        r"D:\ScamDetectProj\DialogueGen\ScamCallSynth\Main\EdgeCallSynth\dataset_output\audio",
        fname,
    )
    print("--- %s (expected: %s) ---" % (fname, expected))
    t0 = time.time()
    wf, sr = load_and_preprocess(fp)
    feat = extract_mfcc_features(wf, sr=sr).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = F.softmax(model(feat), dim=1).squeeze().cpu().numpy()
    scam_p = probs[1]
    legit_p = probs[0]
    pred = "SCAM" if scam_p >= 0.5 else "LEGITIMATE"
    correct = "OK" if pred == expected else "FAIL"
    print("  SCAM: %.4f  LEGIT: %.4f  -> %s [%s]" % (scam_p, legit_p, pred, correct))

print("Done!")

