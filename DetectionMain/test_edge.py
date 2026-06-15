"""Test edge case with best checkpoint."""
import torch
import sys
sys.path.insert(0, '.')
from safetensors.torch import load_file
from src.model import ScamClassifier
from src.config import Config
from transformers import AutoTokenizer

ckpt = Config.CHECKPOINT_DIR / "checkpoint-339"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(str(ckpt))
model = ScamClassifier()
model.load_state_dict(load_file(str(ckpt / "model.safetensors")))
model.to(device)
model.eval()
print(f"Loaded checkpoint-339 on {device}")

text = "Hello, this is the fraud department. We detected suspicious activity. We will never ask for your OTP. Please visit your nearest branch."
enc = tokenizer(text, truncation=True, padding="max_length", max_length=512, return_tensors="pt")
with torch.no_grad():
    logits = model(input_ids=enc["input_ids"].to(device), attention_mask=enc["attention_mask"].to(device))["logits"]

probs = torch.softmax(logits, dim=-1)[0]
scam_p, legit_p = float(probs[1]), float(probs[0])
pred = "SCAM" if scam_p > 0.5 else "LEGITIMATE"

print(f"\nResult: {pred}")
print(f"SCAM:       {scam_p:.4f}")
print(f"LEGITIMATE: {legit_p:.4f}")

if pred == "LEGITIMATE" and legit_p > 0.9:
    print("*** FIXED! ***")
elif pred == "LEGITIMATE":
    print("Fixed but low confidence")
else:
    print("Still misclassified")
