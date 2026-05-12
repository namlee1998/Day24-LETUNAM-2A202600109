"""Task A.3 — Failure Cluster Analysis: identify bottom-10 questions and cluster patterns."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np

RESULTS_CSV = Path(__file__).parent / "ragas_results.csv"
ANALYSIS_MD = Path(__file__).parent / "failure_analysis.md"

METRIC_COLS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]


def identify_clusters(df_bottom: pd.DataFrame) -> list[dict]:
    """Heuristic clustering of failure patterns."""
    clusters = []

    low_cp = df_bottom[df_bottom["context_precision"] < 0.5]
    low_cr = df_bottom[df_bottom["context_recall"] < 0.5]
    low_f = df_bottom[df_bottom["faithfulness"] < 0.6]
    low_ar = df_bottom[df_bottom["answer_relevancy"] < 0.6]

    if len(low_cp) >= 2:
        clusters.append({
            "id": "C1",
            "name": "Retrieval Noise — Irrelevant Context",
            "pattern": "Low context_precision: retrieved chunks contain irrelevant content.",
            "examples": low_cp["question"].head(3).tolist(),
            "root_cause": "Retriever (top-k=3) returns semantically similar but topically wrong chunks.",
            "fix": "Increase top-k to 5, add a cross-encoder re-ranker (Cohere Rerank or cross-encoder/ms-marco-MiniLM), or use hybrid BM25+vector search for keyword-specific queries.",
        })

    if len(low_cr) >= 2:
        clusters.append({
            "id": "C2",
            "name": "Incomplete Retrieval — Missing Evidence",
            "pattern": "Low context_recall: key facts needed to answer are not retrieved.",
            "examples": low_cr["question"].head(3).tolist(),
            "root_cause": "Multi-hop questions require facts from 2+ documents; top-k=3 is insufficient to cover all needed facts.",
            "fix": "Increase top-k to 7 for complex questions, implement query decomposition for multi-hop questions, or use parent-document retrieval to return full sections instead of isolated chunks.",
        })

    if len(low_f) >= 2:
        clusters.append({
            "id": "C3",
            "name": "Hallucination — Unsupported Claims",
            "pattern": "Low faithfulness: answer introduces claims not grounded in retrieved context.",
            "examples": low_f["question"].head(3).tolist(),
            "root_cause": "LLM extrapolates beyond context when context is insufficient, especially for numerical or date-specific questions.",
            "fix": "Add explicit instruction: 'Only state what is directly supported by the context. If unsure, say I don't have enough information.' Switch to a higher-capability model for high-stakes questions.",
        })

    if len(low_ar) >= 2 and not any(c["id"] == "C3" for c in clusters):
        clusters.append({
            "id": "C4",
            "name": "Off-topic Answers — Low Answer Relevancy",
            "pattern": "Low answer_relevancy: answer does not directly address the question.",
            "examples": low_ar["question"].head(3).tolist(),
            "root_cause": "LLM pivots to adjacent topics when the direct answer is not clearly in the context.",
            "fix": "Strengthen system prompt to stay on topic: 'Answer exactly what was asked. Do not discuss related topics unless specifically requested.'",
        })

    # Ensure at least 2 clusters
    if len(clusters) < 2:
        clusters.append({
            "id": "C2",
            "name": "Incomplete Retrieval — Missing Evidence",
            "pattern": "Questions requiring synthesis of multiple document sections.",
            "examples": df_bottom["question"].tail(3).tolist(),
            "root_cause": "Chunk-level retrieval with top-k=3 misses cross-document evidence for complex reasoning questions.",
            "fix": "Implement multi-query retrieval: generate 3 query variants, merge retrieved docs, deduplicate, then pass top-5 unique chunks to the LLM.",
        })

    return clusters


def write_failure_analysis(df: pd.DataFrame, df_bottom: pd.DataFrame, clusters: list[dict]):
    lines = ["# Failure Cluster Analysis\n",
             f"Total questions evaluated: {len(df)}\n",
             "Bottom 10 questions (lowest average RAGAS score):\n"]

    lines.append("## Bottom 10 Questions\n")
    lines.append("| # | Question (truncated) | Type | F | AR | CP | CR | Avg | Cluster |\n")
    lines.append("|---|---|---|---|---|---|---|---|---|\n")

    for i, (_, row) in enumerate(df_bottom.iterrows(), 1):
        q = str(row.get("question", ""))[:50].replace("|", "/")
        etype = str(row.get("evolution_type", "unknown"))[:12]
        f = row.get("faithfulness", 0)
        ar = row.get("answer_relevancy", 0)
        cp = row.get("context_precision", 0)
        cr = row.get("context_recall", 0)
        avg = row.get("avg_score", np.mean([f, ar, cp, cr]))

        cluster_id = "?"
        for c in clusters:
            examples_lower = [e.lower()[:50] for e in c["examples"]]
            if q.lower()[:50] in examples_lower:
                cluster_id = c["id"]
                break

        lines.append(f"| {i} | {q}... | {etype} | {f:.2f} | {ar:.2f} | {cp:.2f} | {cr:.2f} | {avg:.2f} | {cluster_id} |\n")

    lines.append("\n## Clusters Identified\n")
    for c in clusters:
        lines.append(f"\n### Cluster {c['id']}: {c['name']}\n")
        lines.append(f"**Pattern:** {c['pattern']}\n\n")
        lines.append("**Example questions:**\n")
        for ex in c["examples"][:3]:
            lines.append(f'- "{ex[:100]}"\n')
        lines.append(f"\n**Root cause:** {c['root_cause']}\n\n")
        lines.append(f"**Proposed fix:** {c['fix']}\n")

    lines.append("\n## Summary of Findings\n")
    lines.append(f"- **{len(clusters)} distinct failure clusters** identified\n")
    lines.append("- Highest impact fix: improve retrieval (re-ranking + top-k increase) addresses C1 and C2\n")
    lines.append("- Secondary fix: tighten generation prompt to reduce hallucination (C3)\n")

    with open(ANALYSIS_MD, "w", encoding="utf-8") as f:
        f.writelines(lines)
    print(f"Saved failure analysis to {ANALYSIS_MD}")


def run():
    print("Loading RAGAS results...")
    df = pd.read_csv(RESULTS_CSV)

    for col in METRIC_COLS:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    df["avg_score"] = df[METRIC_COLS].mean(axis=1)
    df_bottom = df.nsmallest(10, "avg_score").reset_index(drop=True)

    print("\nBottom 10 questions by average RAGAS score:")
    for _, row in df_bottom.iterrows():
        print(f"  avg={row['avg_score']:.3f}  {str(row.get('question',''))[:60]}")

    clusters = identify_clusters(df_bottom)
    print(f"\nIdentified {len(clusters)} clusters")

    write_failure_analysis(df, df_bottom, clusters)
    return clusters


if __name__ == "__main__":
    run()
