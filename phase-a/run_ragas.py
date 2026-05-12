"""Task A.2 — Run RAGAS 4 Metrics on testset_v1.csv."""
import os
import sys
import json
import ast
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from datasets import Dataset
from openai import OpenAI
from ragas import evaluate
from ragas.metrics import Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall
from ragas.llms import llm_factory

from rag.pipeline import get_rag_chain, build_index, load_index, INDEX_PATH, query_rag_v2

TESTSET_CSV = Path(__file__).parent / "testset_v1.csv"
RESULTS_CSV = Path(__file__).parent / "ragas_results.csv"
SUMMARY_JSON = Path(__file__).parent / "ragas_summary.json"


def run_rag_on_testset(df: pd.DataFrame) -> list[dict]:
    """Run RAG pipeline on every question in the test set."""
    if INDEX_PATH.exists():
        db = load_index()
    else:
        print("Building RAG index first...")
        db = build_index()

    results = []
    total = len(df)
    for i, row in df.iterrows():
        question = row["question"]
        ground_truth = str(row.get("ground_truth", ""))
        print(f"  [{i+1}/{total}] {question[:60]}...")

        answer, contexts = query_rag_v2(question, db, top_k=3)

        results.append({
            "question": question,
            "answer": answer,
            "contexts": contexts,
            "ground_truth": ground_truth,
        })
    return results


def _safe_contexts(val) -> list[str]:
    """Parse contexts column whether it is a list or a string repr of a list."""
    if isinstance(val, list):
        return val
    if isinstance(val, str) and val.startswith("["):
        try:
            return ast.literal_eval(val)
        except Exception:
            return [val]
    return [str(val)] if val else []


def run_evaluation():
    print("Loading testset...")
    df = pd.read_csv(TESTSET_CSV)
    print(f"  {len(df)} questions loaded")

    print("\nRunning RAG pipeline on test questions...")
    results_data = run_rag_on_testset(df)

    openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    ragas_llm = llm_factory("gpt-4o-mini", client=openai_client)
    dataset = Dataset.from_list(results_data)

    print("\nRunning RAGAS evaluation (this may take 10-15 minutes)...")
    scores = evaluate(
        dataset,
        metrics=[Faithfulness(), AnswerRelevancy(), ContextPrecision(), ContextRecall()],
        llm=ragas_llm,
        raise_exceptions=False,
    )

    results_df = scores.to_pandas()
    # Add question column back
    results_df["question"] = [r["question"] for r in results_data]
    results_df["answer"] = [r["answer"] for r in results_data]
    results_df.to_csv(RESULTS_CSV, index=False, encoding="utf-8")
    print(f"\nSaved per-question results to {RESULTS_CSV}")

    # RAGAS 0.4.x key names match class names lowercased
    scores_dict = scores.to_pandas().mean(numeric_only=True).to_dict()
    def _get(keys):
        for k in keys:
            if k in scores_dict:
                return float(scores_dict[k])
        return 0.0

    summary = {
        "faithfulness": _get(["faithfulness"]),
        "answer_relevancy": _get(["answer_relevancy"]),
        "context_precision": _get(["context_precision"]),
        "context_recall": _get(["context_recall"]),
        "n_questions": len(df),
    }
    with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary to {SUMMARY_JSON}")

    print("\n=== RAGAS Summary ===")
    for k, v in summary.items():
        if isinstance(v, float):
            status = "✓" if v >= 0.75 else "✗"
            print(f"  {status} {k:25s}: {v:.4f}")
    return summary


if __name__ == "__main__":
    run_evaluation()
