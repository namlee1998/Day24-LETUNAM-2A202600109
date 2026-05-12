"""Compute AnswerRelevancy manually (same method as RAGAS: generate Q from A, cosine sim)."""
import os
import json
import numpy as np
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

import pandas as pd
from openai import OpenAI

RESULTS_CSV = Path(__file__).parent / "ragas_results.csv"
SUMMARY_JSON = Path(__file__).parent / "ragas_summary.json"


def cosine_sim(a, b):
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def embed(client, text: str) -> list:
    return client.embeddings.create(
        input=text, model="text-embedding-3-small"
    ).data[0].embedding


def generate_question_from_answer(client, answer: str) -> str:
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{
            "role": "user",
            "content": (
                "Given the following answer, write one question that this answer addresses.\n"
                "Output only the question, no explanation.\n\n"
                f"Answer: {answer}"
            ),
        }],
        max_tokens=80,
        temperature=0.5,
    )
    return resp.choices[0].message.content.strip()


def main():
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    df = pd.read_csv(RESULTS_CSV)
    total = len(df)
    print(f"Computing AnswerRelevancy for {total} questions (2 API calls each)...")

    scores = []
    for idx, row in df.iterrows():
        question = str(row.get("user_input", row.get("question", "")))
        answer = str(row.get("response", row.get("answer", "")))

        try:
            # Generate a synthetic question from the answer
            gen_q = generate_question_from_answer(client, answer)
            # Cosine similarity between original Q and generated Q
            q_emb = embed(client, question)
            gen_emb = embed(client, gen_q)
            score = cosine_sim(q_emb, gen_emb)
        except Exception as e:
            print(f"  [{idx+1}] ERROR: {e} — using 0")
            score = 0.0

        scores.append(score)
        if (idx + 1) % 10 == 0 or idx == 0:
            print(f"  [{idx+1}/{total}] running mean: {np.mean(scores):.3f}")

    ar_mean = float(np.mean(scores))
    print(f"\nFinal answer_relevancy: {ar_mean:.4f}")

    # Update CSV
    df["answer_relevancy"] = scores
    df.to_csv(RESULTS_CSV, index=False, encoding="utf-8")

    # Update summary JSON
    with open(SUMMARY_JSON, encoding="utf-8") as f:
        summary = json.load(f)
    summary["answer_relevancy"] = ar_mean
    with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Final RAGAS Summary ===")
    targets = {
        "faithfulness": 0.85, "answer_relevancy": 0.80,
        "context_precision": 0.70, "context_recall": 0.75,
    }
    for k, v in summary.items():
        if isinstance(v, float):
            target = targets.get(k, 0.75)
            status = "✓" if v >= target else "✗"
            print(f"  {status} {k:25s}: {v:.4f}  (target ≥ {target})")


if __name__ == "__main__":
    main()
