"""
Hard Negative Pair Generator — raw HTTP to OpenRouter API, no extra packages.
Generates .txt files in Transcript/hard_negatives/ to fix false positives.
"""

import json
import logging
import os
import sys
import time
from pathlib import Path

import requests

logger = logging.getLogger(__name__)

API_KEY = os.getenv("OPENROUTER_API_KEY", "sk-or-placeholder-replace-me")
API_URL = "https://openrouter.ai/api/v1/chat/completions"

FREE_MODELS = [
    "google/gemma-4-26b-a4b-it:free",      # Verified working!
    "nex-agi/nex-n2-pro:free",
    "openai/gpt-oss-20b:free",
    "meta-llama/llama-3.3-70b-instruct:free",
]


def call_openrouter(messages, model, max_tokens=4000):
    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0.9}
    try:
        r = requests.post(API_URL, headers=headers, json=body, timeout=120)
        if r.status_code == 200:
            return r.json()["choices"][0]["message"]["content"]
        logger.warning(f"  HTTP {r.status_code}: {r.text[:200]}")
        return None
    except Exception as e:
        logger.warning(f"  Error: {e}")
        return None


def generate_pairs(model, n=40):
    all_pairs = []

    # Type A: scam-sounding but LEGITIMATE
    logger.info("Type A (scam vocab -> LEGITIMATE)...")
    pa = f"""You fix a scam classifier with FALSE POSITIVE problem. It sees "fraud","bank","account","OTP","verify","suspicious" and flags legitimate calls as SCAM.

Output {n} LEGITIMATE transcripts (label=0) that USE those trigger words but are genuinely legit:
- Bank fraud dept: "we NEVER ask for OTP — visit branch"
- HR identity check, credit card verifying real transaction
- Gov agency (tax, census, jury) — real official call
- Hospital verifying patient (HIPAA), insurance claim
- Delivery confirming address, IT security audit

FORMAT: VIC: ...\nCALLER: ... (4-8 turns)

Output ONLY JSON: [{{"text": "VIC: Hello?\\nCALLER: ...", "label": 0}}, ...]"""
    c = call_openrouter([{"role": "user", "content": pa}], model)
    if c:
        c = c.strip()
        if c.startswith("```"): c = c.split("\n", 1)[1].rstrip("`").strip()
        try:
            all_pairs.extend(json.loads(c))
            logger.info(f"  Got {len(all_pairs)}")
        except json.JSONDecodeError:
            logger.error(f"  JSON parse failed: {c[:200]}")

    # Type B: friendly-sounding but SCAM
    logger.info("Type B (friendly -> SCAM)...")
    pb = f"""You fix a classifier that misses SOCIAL ENGINEERING scams that sound friendly.

Output {n} SCAM transcripts (label=1) that sound WARM and CASUAL:
- "Hey it's your cousin, I lost my wallet..."
- Friendly tech support "helping" with computer
- Romance scam building connection, fake charity
- Friendly neighbor needs loan, bogus recruiter
- Utility "loyalty discount" — need details
- "Wrong number" turns friendly then scam

FORMAT: VIC: ...\nCALLER: ... (4-8 turns)

Output ONLY JSON: [{{"text": "VIC: Hello?\\nCALLER: ...", "label": 1}}, ...]"""
    c = call_openrouter([{"role": "user", "content": pb}], model)
    if c:
        c = c.strip()
        if c.startswith("```"): c = c.split("\n", 1)[1].rstrip("`").strip()
        try:
            type_b = json.loads(c)
            all_pairs.extend(type_b)
            logger.info(f"  Total now: {len(all_pairs)}")
        except json.JSONDecodeError:
            logger.error(f"  JSON parse failed: {c[:200]}")

    return all_pairs


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    pairs = []
    used = None
    for model in FREE_MODELS:
        logger.info(f"\n--- {model} ---")
        time.sleep(0.5)
        p = generate_pairs(model, n=35)
        if len(p) >= 15:
            pairs = p
            used = model
            break
        logger.warning(f"  Only {len(p)} pairs, next...")

    if not pairs:
        logger.error("All models failed.")
        sys.exit(1)

    logger.info(f"\nModel used: {used}")
    logger.info(f"Total pairs: {len(pairs)}")

    # Save as .txt files
    base = Path("D:/ScamDetectProj/DetectionMain/Transcript/hard_negatives")
    ld = base / "legitimate"
    sd = base / "scam"
    ld.mkdir(parents=True, exist_ok=True)
    sd.mkdir(parents=True, exist_ok=True)

    a = b = 0
    for i, p in enumerate(pairs):
        txt = p["text"]
        if p["label"] == 0:
            (ld / f"hn_{i:04d}_legit.txt").write_text(txt, encoding="utf-8")
            a += 1
        else:
            (sd / f"hn_{i:04d}_scam.txt").write_text(txt, encoding="utf-8")
            b += 1

    logger.info(f"Saved: {a} legit + {b} scam = {a+b} files")
    logger.info(f"  {ld}")
    logger.info(f"  {sd}")

    for i, p in enumerate(pairs[:3]):
        lb = "LEGIT" if p["label"] == 0 else "SCAM"
        logger.info(f"\n[{lb}] {p['text'][:130].replace(chr(10),' | ')}...")


if __name__ == "__main__":
    main()
