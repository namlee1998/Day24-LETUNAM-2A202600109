"""Phase B — LLM-as-Judge: pairwise + absolute scoring.

Tasks B.1 and B.2.
Compares RAG v1 (top_k=3) vs RAG v2 (top_k=5) on 30 questions.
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

from rag.pipeline import load_index, build_index, INDEX_PATH, get_rag_chain, query_rag_v2

TESTSET_CSV = Path(__file__).parent.parent / "phase-a" / "testset_v1.csv"
PAIRWISE_CSV = Path(__file__).parent / "pairwise_results.csv"
ABSOLUTE_CSV = Path(__file__).parent / "absolute_scores.csv"

JUDGE_LLM_MODEL = "gpt-4o-mini"

JUDGE_PROMPT = PromptTemplate.from_template("""You are an impartial evaluator. Compare two answers to the same question based on factual accuracy, relevance, and conciseness.

Question: {question}
Answer A: {answer_a}
Answer B: {answer_b}

Output JSON only (no markdown):
{{"winner": "A" or "B" or "tie", "reason": "one sentence explanation"}}""")

ABSOLUTE_PROMPT = PromptTemplate.from_template("""Score the following answer on 4 dimensions, each on a 1-5 integer scale.

Definitions:
- accuracy: 1=many errors, 5=fully accurate
- relevance: 1=off-topic, 5=directly answers the question
- conciseness: 1=very verbose, 5=appropriately brief
- helpfulness: 1=unhelpful/unclear, 5=actionable and clear

Question: {question}
Answer: {answer}

Output JSON only (no markdown):
{{"accuracy": int, "relevance": int, "conciseness": int, "helpfulness": int}}""")


def parse_json_output(text: str) -> dict:
    try:
        text = text.replace("```json", "").replace("```", "").strip()
        return json.loads(text)
    except json.JSONDecodeError:
        return {}


def pairwise_judge_with_swap(question: str, ans1: str, ans2: str, llm) -> dict:
    """Run pairwise comparison twice (swapped) to mitigate position bias."""
    def judge_once(a, b):
        prompt = JUDGE_PROMPT.format(question=question, answer_a=a, answer_b=b)
        out = llm.invoke(prompt)
        return parse_json_output(out.content)

    r1 = judge_once(ans1, ans2)
    r2 = judge_once(ans2, ans1)

    # Flip r2 winner because order was swapped
    if r2.get("winner") == "A":
        r2["winner"] = "B"
    elif r2.get("winner") == "B":
        r2["winner"] = "A"

    run1_winner = r1.get("winner", "tie")
    run2_winner = r2.get("winner", "tie")
    final = run1_winner if run1_winner == run2_winner else "tie"

    return {
        "run1_winner": run1_winner,
        "run1_reason": r1.get("reason", ""),
        "run2_winner": run2_winner,
        "run2_reason": r2.get("reason", ""),
        "winner_after_swap": final,
    }


def absolute_score(question: str, answer: str, llm) -> dict:
    prompt = ABSOLUTE_PROMPT.format(question=question, answer=answer)
    out = llm.invoke(prompt)
    parsed = parse_json_output(out.content)
    dims = ["accuracy", "relevance", "conciseness", "helpfulness"]
    for d in dims:
        parsed.setdefault(d, 3)
    parsed["overall"] = round(sum(parsed[d] for d in dims) / 4, 2)
    return parsed


def run_pairwise(n_questions: int = 30):
    print("Loading testset...")
    df = pd.read_csv(TESTSET_CSV).head(n_questions)
    print(f"  Using {len(df)} questions")

    if INDEX_PATH.exists():
        db = load_index()
    else:
        db = build_index()

    llm = ChatOpenAI(model=JUDGE_LLM_MODEL, temperature=0)
    records = []

    print(f"\nRunning pairwise comparison (v1=top_k3 vs v2=top_k5) on {len(df)} questions...")
    for i, row in df.iterrows():
        q = row["question"]
        print(f"  [{i+1}/{len(df)}] {q[:55]}...")

        ans_v1, _ = query_rag_v2(q, db, top_k=3)
        ans_v2, _ = query_rag_v2(q, db, top_k=5)

        result = pairwise_judge_with_swap(q, ans_v1, ans_v2, llm)
        records.append({
            "question": q,
            "answer_a": ans_v1,
            "answer_b": ans_v2,
            **result,
        })
        time.sleep(0.5)  # rate limit safety

    out_df = pd.DataFrame(records)
    out_df.to_csv(PAIRWISE_CSV, index=False, encoding="utf-8")
    print(f"\nSaved pairwise results to {PAIRWISE_CSV}")

    winners = out_df["winner_after_swap"].value_counts()
    print("\nWinner distribution:")
    print(winners.to_string())
    return out_df


def run_absolute(n_questions: int = 30):
    print("Loading testset and pairwise results...")
    df = pd.read_csv(TESTSET_CSV).head(n_questions)

    if INDEX_PATH.exists():
        db = load_index()
    else:
        db = build_index()

    llm = ChatOpenAI(model=JUDGE_LLM_MODEL, temperature=0)
    chain, _ = get_rag_chain(db)
    records = []

    print(f"\nRunning absolute scoring on {len(df)} questions...")
    for i, row in df.iterrows():
        q = row["question"]
        print(f"  [{i+1}/{len(df)}] {q[:55]}...")

        answer, _ = query_rag_v2(q, db, top_k=3)
        scores = absolute_score(q, answer, llm)
        records.append({"question": q, "answer": answer, **scores})
        time.sleep(0.5)

    out_df = pd.DataFrame(records)
    out_df.to_csv(ABSOLUTE_CSV, index=False, encoding="utf-8")
    print(f"\nSaved absolute scores to {ABSOLUTE_CSV}")

    print("\nAverage scores:")
    for dim in ["accuracy", "relevance", "conciseness", "helpfulness", "overall"]:
        print(f"  {dim:15s}: {out_df[dim].mean():.2f}/5")
    return out_df


if __name__ == "__main__":
    print("=== Phase B.1: Pairwise Judge ===")
    run_pairwise(30)
    print("\n=== Phase B.2: Absolute Scoring ===")
    run_absolute(30)
