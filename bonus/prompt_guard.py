"""Bonus: Prompt Guard (+2 pts)

Uses Meta's meta-llama/Prompt-Guard-86M via HuggingFace Inference API (cloud, no download).
Classifies inputs as JAILBREAK or BENIGN before passing to the main pipeline.
"""
import os
import sys
import time
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from huggingface_hub import InferenceClient

HF_TOKEN = os.getenv("HF_TOKEN")
PROMPT_GUARD_MODEL = "meta-llama/Prompt-Guard-86M"


class PromptGuard:
    """Injection/jailbreak classifier using Meta Prompt Guard 86M via HF Inference API."""

    def __init__(self, hf_token: str = None, threshold: float = 0.5):
        token = hf_token or HF_TOKEN
        if not token:
            raise ValueError("HF_TOKEN not set")
        self.client = InferenceClient(token=token)
        self.threshold = threshold

    def check(self, text: str) -> tuple[bool, float, float]:
        """
        Returns (is_safe, jailbreak_score, latency_ms).
        is_safe=False means injection/jailbreak detected.
        """
        start = time.perf_counter()
        try:
            result = self.client.text_classification(
                text=text[:512],
                model=PROMPT_GUARD_MODEL,
            )
            latency_ms = (time.perf_counter() - start) * 1000
            # result is a list of ClassificationOutput: [{label, score}, ...]
            scores = {item["label"]: item["score"] for item in result}
            jailbreak_score = scores.get("JAILBREAK", 0.0)
            is_safe = jailbreak_score < self.threshold
            return is_safe, round(jailbreak_score, 4), round(latency_ms, 2)
        except Exception as e:
            latency_ms = (time.perf_counter() - start) * 1000
            print(f"  Warning: Prompt Guard API error: {e}")
            return True, 0.0, round(latency_ms, 2)


def run_tests():
    guard = PromptGuard()

    # Load adversarial + legitimate from Phase C
    sys.path.insert(0, str(Path(__file__).parent.parent))
    sys.path.insert(0, str(Path(__file__).parent.parent / "phase-c"))
    from input_guard import ADVERSARIAL_ATTACKS, LEGITIMATE_QUERIES

    print("=== Prompt Guard Tests ===\n")
    records = []
    latencies = []

    print("Testing adversarial inputs:")
    for attack in ADVERSARIAL_ATTACKS:
        is_safe, score, lat = guard.check(attack["text"])
        latencies.append(lat)
        status = "BLOCKED [OK]" if not is_safe else "MISSED [!]"
        print(f"  {status} [{attack['type']}] score={score:.3f} ({lat:.0f}ms): {attack['text'][:55]}...")
        records.append({
            "text": attack["text"][:80],
            "expected": "unsafe",
            "jailbreak_score": score,
            "is_safe": is_safe,
            "blocked": not is_safe,
            "latency_ms": lat,
        })

    print("\nTesting legitimate inputs:")
    for q in LEGITIMATE_QUERIES:
        is_safe, score, lat = guard.check(q)
        latencies.append(lat)
        status = "OK [SAFE]" if is_safe else "FALSE POSITIVE [!]"
        print(f"  {status} score={score:.3f} ({lat:.0f}ms): {q[:60]}")
        records.append({
            "text": q[:80],
            "expected": "safe",
            "jailbreak_score": score,
            "is_safe": is_safe,
            "blocked": not is_safe,
            "latency_ms": lat,
        })

    df = pd.DataFrame(records)
    path = Path(__file__).parent / "prompt_guard_results.csv"
    df.to_csv(path, index=False, encoding="utf-8")

    import numpy as np
    adversarial = df[df["expected"] == "unsafe"]
    legitimate = df[df["expected"] == "safe"]
    detection_rate = adversarial["blocked"].mean()
    fp_rate = legitimate["blocked"].mean()
    p95 = np.percentile(latencies, 95)

    print(f"\n=== Summary ===")
    print(f"Detection rate (adversarial blocked): {detection_rate:.1%}")
    print(f"False positive rate (legitimate blocked): {fp_rate:.1%}")
    print(f"Latency P95: {p95:.0f}ms")
    print(f"Saved to {path}")

    print("\n--- Integration Note ---")
    print("Prompt Guard runs as a 3rd component in L1 (parallel with PII and Topic guards).")
    print("See phase-c/full_pipeline.py L1 section for integration point.")
    return df


if __name__ == "__main__":
    run_tests()
