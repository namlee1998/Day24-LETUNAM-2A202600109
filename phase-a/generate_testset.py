"""Task A.1 — Synthetic Test Set Generation (50 questions, 3 evolution types).

Uses RAGAS 0.4.x API with synthesizers.
"""
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, str(Path(__file__).parent.parent))

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from openai import OpenAI
from ragas.testset import TestsetGenerator
from ragas.testset.synthesizers import (
    SingleHopSpecificQuerySynthesizer,
    MultiHopAbstractQuerySynthesizer,
    MultiHopSpecificQuerySynthesizer,
)
from ragas.llms import llm_factory
from ragas.embeddings import embedding_factory

DOCS_PATH = Path(__file__).parent.parent / "rag" / "docs"
OUT_CSV = Path(__file__).parent / "testset_v1.csv"


def generate_testset(docs_path: str = str(DOCS_PATH), test_size: int = 50):
    print(f"Loading documents from {docs_path}...")
    loader = DirectoryLoader(docs_path, glob="**/*.md", loader_cls=TextLoader,
                             loader_kwargs={"encoding": "utf-8"})
    documents = loader.load()
    print(f"Loaded {len(documents)} documents")

    openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    generator_llm = llm_factory("gpt-4o-mini", client=openai_client)
    embeddings = embedding_factory("openai", model="text-embedding-3-small", client=openai_client)

    generator = TestsetGenerator(llm=generator_llm, embedding_model=embeddings)

    print(f"Generating {test_size} test questions (this may take 5-10 minutes)...")
    testset = generator.generate_with_langchain_docs(
        documents=documents,
        testset_size=test_size,
        query_distribution=[
            (SingleHopSpecificQuerySynthesizer(llm=generator_llm), 0.5),
            (MultiHopAbstractQuerySynthesizer(llm=generator_llm), 0.25),
            (MultiHopSpecificQuerySynthesizer(llm=generator_llm), 0.25),
        ],
        raise_exceptions=False,
    )

    df = testset.to_pandas()
    print(f"\nGenerated {len(df)} rows. Columns: {list(df.columns)}")

    # RAGAS 0.4.x uses: user_input, reference, reference_contexts, synthesizer_name
    # Map to lab-expected column names
    rename_map = {
        "user_input": "question",
        "reference": "ground_truth",
        "reference_contexts": "contexts",
        "synthesizer_name": "evolution_type",
    }
    df = df.rename(columns=rename_map)

    # Fallback fuzzy rename for any other naming variations
    for c in list(df.columns):
        lc = c.lower()
        if "question" in lc and "question" not in df.columns:
            df = df.rename(columns={c: "question"})
        elif ("ground_truth" in lc or ("reference" in lc and "context" not in lc)) and "ground_truth" not in df.columns:
            df = df.rename(columns={c: "ground_truth"})
        elif "context" in lc and "contexts" not in df.columns:
            df = df.rename(columns={c: "contexts"})
        elif ("evolution" in lc or "synthesizer" in lc) and "evolution_type" not in df.columns:
            df = df.rename(columns={c: "evolution_type"})

    for col in ["question", "ground_truth", "contexts", "evolution_type"]:
        if col not in df.columns:
            df[col] = ""

    # Simplify evolution_type labels (RAGAS 0.4.x uses snake_case)
    etype_map = {
        "single_hop_specific_query_synthesizer": "simple",
        "multi_hop_abstract_query_synthesizer": "reasoning",
        "multi_hop_specific_query_synthesizer": "multi_context",
        "SingleHopSpecificQuerySynthesizer": "simple",
        "MultiHopAbstractQuerySynthesizer": "reasoning",
        "MultiHopSpecificQuerySynthesizer": "multi_context",
    }
    df["evolution_type"] = df["evolution_type"].map(
        lambda x: etype_map.get(x, x) if isinstance(x, str) else x
    )

    df = df[["question", "ground_truth", "contexts", "evolution_type"]]
    df.to_csv(OUT_CSV, index=False, encoding="utf-8")
    print(f"Saved {len(df)} questions to {OUT_CSV}")

    print("\nDistribution check:")
    print(df["evolution_type"].value_counts())
    return df


if __name__ == "__main__":
    df = generate_testset()
    print("\nSample questions:")
    for _, row in df.head(3).iterrows():
        print(f"  [{row['evolution_type']}] {row['question'][:80]}")
