"""Bonus: SelfCheckGPT (+4 pts)

Implements consistency-based hallucination detection by asking the model to inspect its own RAG answer.
Uses a self-check prompt to classify risk and a sampling consistency score as a second signal.
"""
import json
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
from langchain_core.prompts import PromptTemplate

from rag.pipeline import load_index, build_index, INDEX_PATH, RAG_PROMPT

TESTSET_CSV = Path(__file__).parent.parent / "phase-a" / "testset_v1.csv"
OUTPUT_CSV = Path(__file__).parent / "selfcheck_gpt_results.csv"

SELF_CHECK_PROMPT = PromptTemplate.from_template(
    """You are an internal self-checker for a RAG-generated answer.
Your job is to verify whether the answer is fully supported by the retrieved context and whether it contains hallucinated or unsupported claims.

Question: {question}
Answer: {answer}
Context:
{context}

Output JSON only with keys:
{"hallucination_risk": "high" or "medium" or "low", "confidence": "high" or "medium" or "low", "recommendation": "accept" or "revise" or "reject", "reason": "one sentence explanation"}
"""
)

SELF_CHECK_MODEL = "gpt-4o-mini"
CHECK_TEMPERATURE = 0
SAMPLE_MODEL = "gpt-4o-mini"
SAMPLE_TEMPERATURE = 0.7


def parse_json_output(text: str) -> dict:
    try:
        clean = text.replace("```json", "").replace("```", "").strip()
        return json.loads(clean)
    except json.JSONDecodeError:
        return {}


def normalize_text(text: str) -> str:
    cleaned = " ".join(text.lower().strip().split())
    for ch in ".,;:!?\"'()[]{}<>":
        cleaned = cleaned.replace(ch, "")
    return cleaned


def similarity_ratio(a: str, b: str) -> float:
    a_tokens = set(normalize_text(a).split())
    b_tokens = set(normalize_text(b).split())
    if not a_tokens or not b_tokens:
        return 0.0
    return len(a_tokens & b_tokens) / len(a_tokens | b_tokens)


def build_rag_chain(db, temperature: float = 0.0, top_k: int = 5):
    llm = ChatOpenAI(model=SAMPLE_MODEL, temperature=temperature)
    return RetrievalQA.from_chain_type(
        llm=llm,
        retriever=db.as_retriever(search_kwargs={"k": top_k}),
        return_source_documents=True,
        chain_type_kwargs={"prompt": RAG_PROMPT},
    )


def self_check(question: str, answer: str, context: str, llm) -> dict:
    prompt = SELF_CHECK_PROMPT.format(question=question, answer=answer, context=context)
    out = llm.invoke(prompt)
    parsed = parse_json_output(out.content)
    return {
        "hallucination_risk": parsed.get("hallucination_risk", "medium"),
        "confidence": parsed.get("confidence", "medium"),
        "recommendation": parsed.get("recommendation", "revise"),
        "reason": parsed.get("reason", "Unable to parse self-check output."),
    }


def run_selfcheck(n_questions: int = 30, sample_count: int = 4):
    print("Loading testset...")
    df = pd.read_csv(TESTSET_CSV).head(n_questions)
    if INDEX_PATH.exists():
        db = load_index()
    else:
        db = build_index()

    sample_chain = build_rag_chain(db, temperature=SAMPLE_TEMPERATURE, top_k=5)
    consistency_llm = ChatOpenAI(model=SELF_CHECK_MODEL, temperature=CHECK_TEMPERATURE)
    records = []

    print(f"Running SelfCheckGPT on {len(df)} questions...")
    for i, row in df.iterrows():
        q = row["question"]
        print(f"  [{i+1}/{len(df)}] {q[:70]}...")

        answers = []
        contexts = None
        for _ in range(sample_count):
            result = sample_chain.invoke({"query": q})
            answer = result["result"]
            answers.append(answer)
            if contexts is None:
                contexts = [doc.page_content for doc in result["source_documents"]]

        consensus_answer = answers[0]
        context_text = "\n\n".join(contexts or [""])
        check = self_check(q, consensus_answer, context_text, consistency_llm)

        similarity_scores = [similarity_ratio(consensus_answer, ans) for ans in answers[1:]]
        mean_similarity = sum(similarity_scores) / len(similarity_scores) if similarity_scores else 1.0
        low_consistency = mean_similarity < 0.80
        flagged = (check["hallucination_risk"] in {"high", "medium"}) or low_consistency

        records.append({
            "question": q,
            "answer": consensus_answer,
            "hallucination_risk": check["hallucination_risk"],
            "confidence": check["confidence"],
            "recommendation": check["recommendation"],
            "reason": check["reason"],
            "mean_consistency": round(mean_similarity, 3),
            "flagged_for_review": flagged,
            "sample_count": sample_count,
            "sampled_answers": " ||| ".join([a[:120].replace("\n", " ") for a in answers]),
        })
        time.sleep(0.5)

    out_df = pd.DataFrame(records)
    out_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    flagged_rate = out_df["flagged_for_review"].mean()
    print(f"\nSaved SelfCheckGPT results to {OUTPUT_CSV}")
    print(f"Flagged review rate: {flagged_rate:.1%}")
    return out_df


if __name__ == "__main__":
    run_selfcheck(30, sample_count=4)
