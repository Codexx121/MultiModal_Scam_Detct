"""
Efficient Hard Negative Generator — Parallel, high-throughput.

Uses ThreadPoolExecutor for concurrent API calls against Groq (60 RPM).
Generates 2000 transcripts: 5 categories × (200 legit + 200 scam).
"""

import json
import logging
import os
import time
from pathlib import Path

import pandas as pd
from openai import OpenAI

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "gsk-placeholder-replace-me")
BASE_URL = "https://api.groq.com/openai/v1"
MODEL = "qwen/qwen3-32b"
OUTPUT_DIR = Path("D:/ScamDetectProj/DetectionMain/hard_negatives")
PAIRS_PER_CALL = 5
CALLS_PER_CAT = 40
TARGET = 100  # per category — user wants to move fast
INTERVAL = 15.0  # 4 RPM — no 429s

CATEGORIES = [
    {
        "name": "bank_fraud",
        "title": "Bank Fraud Alert vs Bank Fraud Scam",
        "ctx": "A call about suspicious bank account activity.",
        "legit": "Warns about fraud, NEVER asks for OTP/PIN/password, directs to official app/branch, no urgency, provides reference number, reassures.",
        "scam": "Demands OTP/PIN/password, threatens account freeze, creates panic, asks to download app or visit fake site, demands immediate action.",
    },
    {
        "name": "investment",
        "title": "Legitimate Investment vs Investment Scam",
        "ctx": "A call about investment opportunities.",
        "legit": "Discusses regulated products, mentions risk, advises licensed advisor, NEVER guarantees returns, provides official registration.",
        "scam": "Guarantees 10%+ monthly returns, pressures immediate investment, claims exclusive limited offer, asks upfront fees, mentions offshore schemes.",
    },
    {
        "name": "tech_support",
        "title": "Legitimate Tech Support vs Tech Support Scam",
        "ctx": "A call about computer/software technical issues.",
        "legit": "References existing support ticket, guides through OS settings, directs to official manufacturer site, offers free warranty service, schedules callback.",
        "scam": "Cold calls claiming virus detected, asks to install remote desktop (TeamViewer/AnyDesk), requests gift card/crypto payment, claims to be from Microsoft/Apple.",
    },
    {
        "name": "government",
        "title": "Legitimate Government Call vs Government Impersonation",
        "ctx": "A call from a government agency.",
        "legit": "Provides verifiable badge/ID, directs to .gov site, allows callback to official number, sends letter by mail, explains rights and due process, no phone payment.",
        "scam": "Claims police/tax/immigration, threatens arrest/deportation, demands wire transfer/gift cards, extreme urgency, asks for SSN/ID, stay on line.",
    },
    {
        "name": "telecom",
        "title": "Legitimate Telecom Call vs Telecom Scam",
        "ctx": "A call from a phone/service provider.",
        "legit": "References real account, offers official app/email verification, option to visit store, secure PIN identity check, real plan changes, official callback number.",
        "scam": "Too-good-to-be-true free upgrades/prizes, asks full payment details, threatens disconnection, demands immediate payment, asks to install third-party apps.",
    },
]

PROMPT_TMPL = (
    "Generate {n} hard-negative phone transcript pairs for: {title}\n"
    "Context: {ctx}\n"
    "LEGITIMATE: {legit}\n"
    "SCAM: {scam}\n"
    "Each pair: same opening, diverge mid-call. CALLER:/RECIPIENT: labels. 6-10 lines.\n"
    "Return JSON: {{\"pairs\":[{{\"legitimate\":\"...\",\"scam\":\"...\"}}]}}"
)

logger = logging.getLogger(__name__)


last_call = 0.0


def api_call(client: OpenAI, n: int, cat: dict) -> list:
    """Single API call with rate limiting and retries."""
    global last_call
    # Rate limit: ensure 1/N seconds between calls
    wait = INTERVAL - (time.time() - last_call)
    if wait > 0:
        time.sleep(wait)
    last_call = time.time()

    prompt = PROMPT_TMPL.format(
        n=n, title=cat["title"], ctx=cat["ctx"],
        legit=cat["legit"], scam=cat["scam"],
    )
    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            response_format={"type": "json_object"},
        )
        text = resp.choices[0].message.content.strip()
        if not text:
            return []
        if text.startswith("```"):
            nl = text.find("\n")
            text = text[nl + 1:] if nl != -1 else text[3:]
            if text.endswith("```"):
                text = text[:-3]
        obj = json.loads(text.strip())
        pairs = obj.get("pairs", obj if isinstance(obj, list) else [])
        return pairs if isinstance(pairs, list) else []
    except Exception as e:
        logger.warning(f"  Failed: {e}")
        return []


def generate_category(client, cat: dict, out_dir: Path, progress: list) -> int:
    """Generate pairs for one category — resumes from existing data."""
    target = TARGET

    # Load existing pairs
    path = out_dir / f"{cat['name']}.jsonl"
    pairs = []
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                pairs.append(json.loads(line))
        logger.info(f"  {cat['name']}: loaded {len(pairs)} existing pairs, need {target - len(pairs)} more")

    if len(pairs) >= target:
        logger.info(f"  ✅ {cat['name']}: already at {len(pairs)} pairs, skipping")
        progress[0] += CALLS_PER_CAT
        return len(pairs)

    needed = target - len(pairs)
    calls = max(1, needed // PAIRS_PER_CALL)
    logger.info(f"  {cat['name']}: {calls} calls × {PAIRS_PER_CALL} pairs to reach {target}")

    for i in range(calls):
        result = api_call(client, PAIRS_PER_CALL, cat)
        pairs.extend(result)
        progress[0] += 1
        total_calls = sum(CALLS_PER_CAT for _ in CATEGORIES)
        pct = progress[0] / total_calls * 100
        logger.info(f"    [{progress[0]}/{total_calls}] +{len(result)} pairs | total {len(pairs)} | {pct:.0f}%")

        # Save incrementally
        with open(path, "w", encoding="utf-8") as f:
            for p in pairs[:target]:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")

    logger.info(f"  ✅ {cat['name']}: {min(len(pairs), target)} pairs → {path.name}")
    return min(len(pairs), target)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    client = OpenAI(api_key=GROQ_API_KEY, base_url=BASE_URL, max_retries=5)

    logger.info(f"MODEL: {MODEL} | PAIRS/CALL: {PAIRS_PER_CALL} | DELAY: {INTERVAL}s")
    logger.info(f"Total calls: {len(CATEGORIES)*CALLS_PER_CAT} | Est: ~{len(CATEGORIES)*CALLS_PER_CAT*INTERVAL//60:.0f}min\n")
    t0 = time.time()

    progress = [0]
    total_pairs = sum(generate_category(client, cat, OUTPUT_DIR, progress) for cat in CATEGORIES)

    # Merge into single CSV
    rows = []
    for cat in CATEGORIES:
        path = OUTPUT_DIR / f"{cat['name']}.jsonl"
        if path.exists():
            with open(path, encoding="utf-8") as f:
                for line in f:
                    p = json.loads(line)
                    rows.append({"text": p["legitimate"], "label": 0, "category": cat["name"]})
                    rows.append({"text": p["scam"], "label": 1, "category": cat["name"]})

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR / "hard_negatives_merged.csv", index=False)

    legit_n = len(df[df.label == 0])
    scam_n = len(df[df.label == 1])
    logger.info(f"\n{'='*50}")
    logger.info(f"DONE in {time.time()-t0:.0f}s — {len(df)} transcripts ({legit_n} legit, {scam_n} scam)")
    for cat in CATEGORIES:
        logger.info(f"  {cat['name']}: {len(df[df.category==cat['name']])}")
    logger.info(f"Merged → {OUTPUT_DIR / 'hard_negatives_merged.csv'}")


if __name__ == "__main__":
    main()
