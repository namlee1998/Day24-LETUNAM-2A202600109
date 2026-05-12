"""Bonus: Cross-Judge Protocol (+3 pts)

Uses two OpenAI models (gpt-4o-mini and gpt-4o) as dual judges.
Aggregates by majority vote for more reliable verdicts.
"""
import os
import sys
import json
import time
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate

PAIRWISE_CSV = Path(__file__).parent.parent / "phase-b" / "pairwise_results.csv"
CROSS_JUDGE_CSV = Path(__file__).parent / "cross_judge_results.csv"

JUDGE_PROMPT = PromptTemplate.from_template("""You are an impartial evaluator. Compare two answers to the same question based on:
1. Factual accuracy
2. Relevance to the question
3. Conciseness

Question: {question}
Answer A: {answer_a}
Answer B: {answer_b}

Output JSON only (no markdown, no explanation outside JSON):
{{"winner": "A" or "B" or "tie", "confidence": "high" or "medium" or "low", "reason": "one sentence"}}""")


def parse_json(text: str) -> dict:
    try:
        text = text.replace("```json", "").replace("```", "").strip()
        return json.loads(text)
    except Exception:
        return {"winner": "tie", "confidence": "low", "reason": "parse error"}


def single_judge(question: str, ans_a: str, ans_b: str, llm) -> dict:
    """One judge call (no swap — for cross-judge we rely on model diversity instead)."""
    prompt = JUDGE_PROMPT.format(question=question, answer_a=ans_a, answer_b=ans_b)
    out = llm.invoke(prompt)
    return parse_json(out.content)


def cross_judge_majority(question: str, ans_a: str, ans_b: str,
                          llm_a, llm_b) -> dict:
    """Run both judges, aggregate by majority vote."""
    r_mini = single_judge(question, ans_a, ans_b, llm_a)
    r_full = single_judge(question, ans_a, ans_b, llm_b)

    w_mini = r_mini.get("winner", "tie")
    w_full = r_full.get("winner", "tie")

    if w_mini == w_full:
        final = w_mini
        agreement = "agree"
    else:
        final = "tie"
        agreement = "disagree"

    return {
        "judge_mini_winner": w_mini,
        "judge_mini_conf": r_mini.get("confidence", ""),
        "judge_mini_reason": r_mini.get("reason", ""),
        "judge_full_winner": w_full,
        "judge_full_conf": r_full.get("confidence", ""),
        "judge_full_reason": r_full.get("reason", ""),
        "final_winner": final,
        "agreement": agreement,
    }


def run():
    print("Loading pairwise results...")
    df = pd.read_csv(PAIRWISE_CSV).head(30)

    llm_mini = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    llm_full = ChatOpenAI(model="gpt-4o", temperature=0)

    records = []
    print(f"\nRunning cross-judge on {len(df)} question pairs...")
    for i, row in df.iterrows():
        q = row["question"]
        ans_a = row.get("answer_a", "")
        ans_b = row.get("answer_b", "")
        print(f"  [{i+1}/{len(df)}] {q[:55]}...")

        result = cross_judge_majority(q, ans_a, ans_b, llm_mini, llm_full)
        records.append({
            "question": q[:80],
            "baseline_winner": row.get("winner_after_swap", ""),
            **result,
        })
        time.sleep(0.5)

    out_df = pd.DataFrame(records)
    out_df.to_csv(CROSS_JUDGE_CSV, index=False, encoding="utf-8")
    print(f"\nSaved to {CROSS_JUDGE_CSV}")

    agree_rate = (out_df["agreement"] == "agree").mean()
    consistency = (out_df["final_winner"] == out_df["baseline_winner"]).mean()
    print(f"\nCross-judge agreement rate: {agree_rate:.1%}")
    print(f"Consistency with baseline (single judge): {consistency:.1%}")

    print("\nWinner distribution (cross-judge):")
    print(out_df["final_winner"].value_counts().to_string())

    print("\n--- Interpretation ---")
    if agree_rate >= 0.80:
        print("High agreement (≥80%) between gpt-4o-mini and gpt-4o — single judge is reliable.")
    elif agree_rate >= 0.60:
        print("Moderate agreement — cross-judge provides more reliable verdicts on contested pairs.")
    else:
        print("Low agreement — significant model-level bias detected. Use cross-judge for production.")
    return out_df


if __name__ == "__main__":
    run()
