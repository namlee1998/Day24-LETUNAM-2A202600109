"""Bonus: Semantic Entropy (+4 pts)

Implements a sampling-based semantic entropy approximation for RAG answers.
This follows the Farquhar-style idea of measuring output uncertainty by generating multiple answer samples and computing answer diversity entropy.
"""
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from langchain_openai import ChatOpenAI
from langchain_classic.chains import RetrievalQA

from rag.pipeline import load_index, build_index, INDEX_PATH, RAG_PROMPT

TESTSET_CSV = Path(__file__).parent.parent / "phase-a" / "testset_v1.csv"
OUTPUT_CSV = Path(__file__).parent / "semantic_entropy_results.csv"

SAMPLE_MODEL = "gpt-4o-mini"
TEMPERATURE = 0.7
TOP_K = 5
SAMPLES_PER_QUESTION = 6


def normalize_answer(text: str) -> str:
    normalized = " ".join(text.lower().strip().split())
    for ch in ".,;:!?\"'()[]{}<>":
        normalized = normalized.replace(ch, "")
    return normalized


def entropy_from_frequencies(freqs):
    total = sum(freqs)
    if total == 0:
        return 0.0
    entropy = 0.0
    for count in freqs:
        p = count / total
        entropy -= p * math.log2(p)
    return entropy


def build_rag_chain(db, temperature: float = TEMPERATURE, top_k: int = TOP_K):
    llm = ChatOpenAI(model=SAMPLE_MODEL, temperature=temperature)
    return RetrievalQA.from_chain_type(
        llm=llm,
        retriever=db.as_retriever(search_kwargs={"k": top_k}),
        return_source_documents=True,
        chain_type_kwargs={"prompt": RAG_PROMPT},
    )


def measure_semantic_entropy(question: str, chain, sample_count: int = SAMPLES_PER_QUESTION):
    answers = []
    for _ in range(sample_count):
        result = chain.invoke({"query": question})
        answers.append(result["result"])
        time.sleep(0.25)

    normalized = [normalize_answer(a) for a in answers]
    counts = Counter(normalized)
    entropy = entropy_from_frequencies(counts.values())
    max_entropy = math.log2(min(len(answers), len(counts))) if len(answers) > 1 else 0.0
    normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0.0
    variant_count = len(counts)
    most_common_answer = counts.most_common(1)[0][0] if counts else ""
    return {
        "question": question,
        "entropy_bits": round(entropy, 4),
        "normalized_entropy": round(normalized_entropy, 4),
        "variant_count": variant_count,
        "most_common_answer": most_common_answer[:220],
        "samples": " ||| ".join([a[:120].replace("\n", " ") for a in answers]),
    }


def run_entropy(n_questions: int = 30):
    print("Loading testset...")
    df = pd.read_csv(TESTSET_CSV).head(n_questions)
    if INDEX_PATH.exists():
        db = load_index()
    else:
        db = build_index()

    chain = build_rag_chain(db)
    records = []

    print(f"Running semantic entropy estimation on {len(df)} questions with {SAMPLES_PER_QUESTION} samples each...")
    for i, row in df.iterrows():
        q = row["question"]
        print(f"  [{i+1}/{len(df)}] {q[:70]}...")
        record = measure_semantic_entropy(q, chain, sample_count=SAMPLES_PER_QUESTION)
        records.append(record)

    out_df = pd.DataFrame(records)
    out_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")

    mean_entropy = out_df["entropy_bits"].mean()
    high_uncertainty = (out_df["normalized_entropy"] > 0.5).mean()
    print(f"\nSaved semantic entropy results to {OUTPUT_CSV}")
    print(f"Average entropy: {mean_entropy:.3f} bits")
    print(f"High uncertainty questions (>0.5 normalized entropy): {high_uncertainty:.1%}")
    return out_df


if __name__ == "__main__":
    run_entropy(30)
