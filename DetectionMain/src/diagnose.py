"""Diagnose model predictions — find what the model gets wrong."""
import pandas as pd
import torch
import numpy as np
from safetensors.torch import load_file
from src.model import ScamClassifier, load_pretrained_tokenizer
from src.config import Config
from src.dataset import ScamDataset
from torch.utils.data import DataLoader

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    tokenizer = load_pretrained_tokenizer(str(Config.BEST_MODEL_DIR))
    model = ScamClassifier()
    model.load_state_dict(load_file(str(Config.BEST_MODEL_DIR / 'model.safetensors')))
    model.to(device)
    model.eval()

    test_df = pd.read_csv(Config.TEST_CSV)
    test_dataset = ScamDataset(test_df, tokenizer, max_length=512)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

    # Collect predictions
    all_probs = []
    all_labels = []
    all_preds = []
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels']
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            probs = torch.softmax(outputs['logits'], dim=-1)
            preds = torch.argmax(probs, dim=1)
            all_probs.append(probs.cpu().numpy())
            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    all_probs = np.concatenate(all_probs)
    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)

    # Confidence distribution
    for label_name, label_id in [('LEGITIMATE', 0), ('SCAM', 1)]:
        mask = all_labels == label_id
        if mask.sum() > 0:
            probs_for_class = all_probs[mask, label_id]
            print(f"\n{label_name} (n={mask.sum()}):")
            print(f"  Mean confidence:    {probs_for_class.mean():.4f}")
            print(f"  Min confidence:     {probs_for_class.min():.4f}")
            print(f"  <0.9 confidence:    {(probs_for_class < 0.9).sum()}")
            print(f"  <0.7 confidence:    {(probs_for_class < 0.7).sum()}")

    # Find misclassified
    wrong = all_preds != all_labels
    print(f"\nTOTAL ERRORS: {wrong.sum()} / {len(all_labels)} ({100*wrong.sum()/len(all_labels):.2f}%)")

    # Show each misclassified sample
    for i in np.where(wrong)[0]:
        true_label = all_labels[i]
        pred_label = all_preds[i]
        print(f"\n--- Error #{i} ---")
        print(f"  True: {Config.ID2LABEL[true_label]}  Pred: {Config.ID2LABEL[pred_label]}")
        print(f"  Scam prob: {all_probs[i,1]:.4f}  Legit prob: {all_probs[i,0]:.4f}")
        text = test_df.iloc[i]['text']
        print(f"  Text (first 300 chars): {text[:300]}...")
        print(f"  Text (last 200 chars):  ...{text[-200:]}")

    # Now test with completely synthetic examples not in the dataset
    print("\n" + "="*60)
    print("SYNTHETIC INFERENCE TEST (not in dataset)")
    print("="*60)

    test_cases = [
        ("Hello, I'm calling from Microsoft tech support, your computer has a virus. I need your credit card to fix it.", "EXPECTED: SCAM"),
        ("Hi, I'm just calling to confirm our dinner plans for tonight at 7pm. See you then!", "EXPECTED: LEGIT"),
        ("URGENT: Your bank account has been compromised. Please verify your social security number immediately or your account will be frozen.", "EXPECTED: SCAM"),
        ("Hey mom, just wanted to let you know I'll be home late tonight because of the traffic. Love you!", "EXPECTED: LEGIT"),
        ("Congratulations! You've won a free iPhone! Just pay a small $99 processing fee to claim your prize.", "EXPECTED: SCAM"),
        ("Hi, this is Dr. Smith's office confirming your appointment for tomorrow at 3pm. Please arrive 15 minutes early.", "EXPECTED: LEGIT"),
    ]

    for text, expected in test_cases:
        encoding = tokenizer(text, truncation=True, padding="max_length", max_length=512, return_tensors="pt")
        input_ids = encoding["input_ids"].to(device)
        attention_mask = encoding["attention_mask"].to(device)
        with torch.no_grad():
            probs = model.predict_proba(input_ids, attention_mask)
        pred = "SCAM" if probs[0,1] > 0.5 else "LEGITIMATE"
        print(f"\n{pred} (scam={probs[0,1]:.4f}, legit={probs[0,0]:.4f}) | {expected}")
        print(f"  \"{text[:100]}...\"")

if __name__ == "__main__":
    main()
