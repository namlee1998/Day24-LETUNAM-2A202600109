# Introduction to Retrieval-Augmented Generation (RAG)

## What is RAG?

Retrieval-Augmented Generation (RAG) is an AI framework that enhances large language models (LLMs) by combining them with external knowledge retrieval. Instead of relying solely on knowledge encoded during training, RAG allows a model to fetch relevant documents at inference time and use them as context for generating answers.

RAG was first introduced in the paper "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks" by Lewis et al. (2020) from Facebook AI Research. The core insight is that parametric memory (stored in model weights) and non-parametric memory (stored in external documents) can be combined to produce more accurate and up-to-date responses.

## Why RAG Matters

Traditional LLMs suffer from three fundamental limitations:

**1. Knowledge cutoff:** LLMs are trained on data up to a certain date and cannot access newer information. A model trained in 2023 does not know about events in 2024 or 2025.

**2. Hallucination:** LLMs sometimes generate plausible-sounding but factually incorrect information. Without grounding in external documents, the model must rely on potentially incomplete or inaccurate training data.

**3. Domain specificity:** General-purpose LLMs may lack deep knowledge in specialized domains like medical, legal, or financial fields. Fine-tuning is expensive; RAG provides a cheaper and more flexible alternative.

RAG solves these problems by grounding the model's responses in a curated, up-to-date document corpus. This makes RAG particularly valuable for enterprise applications where accuracy and auditability are critical.

## The RAG Pipeline: Step by Step

A typical RAG pipeline consists of five stages:

### Stage 1: Document Ingestion
Documents (PDFs, web pages, markdown files, database records) are loaded and preprocessed. This includes cleaning HTML, removing headers/footers, and normalizing text encoding.

### Stage 2: Chunking
Documents are split into smaller pieces called chunks. Common strategies:
- **Fixed-size chunking:** Split every N tokens (e.g., 512 tokens)
- **Recursive character splitting:** Split on paragraph boundaries first, then sentences
- **Semantic chunking:** Group sentences by topic using embedding similarity

Chunk size matters significantly. Too small: individual chunks lack context. Too large: irrelevant information dilutes the answer.

### Stage 3: Embedding
Each chunk is converted into a dense vector representation using an embedding model. Popular embedding models include:
- OpenAI `text-embedding-3-small` (1536 dimensions)
- `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions)
- Cohere Embed v3 (1024 dimensions)

The embedding captures semantic meaning, so "dog" and "canine" will have similar vectors even though the words differ.

### Stage 4: Indexing and Retrieval
Chunks and their embeddings are stored in a vector database. At query time, the user's question is embedded using the same model, and the top-k most similar chunks are retrieved using approximate nearest neighbor (ANN) search.

Common vector databases:
- **FAISS** (Facebook AI Similarity Search) — in-memory, fast, open source
- **Chroma** — lightweight, easy to use, persistent storage
- **Pinecone** — managed cloud service, scalable
- **Weaviate** — open source, supports hybrid search
- **Qdrant** — Rust-based, high performance

### Stage 5: Generation
The retrieved chunks are concatenated into a context window and passed to the LLM along with the original question. The LLM generates an answer grounded in the provided context.

A typical prompt template:
```
Given the following context, answer the question. If you cannot find the answer in the context, say "I don't know."

Context:
{retrieved_chunks}

Question: {user_question}
Answer:
```

## RAG vs Fine-Tuning

A common question is when to use RAG versus fine-tuning. The decision depends on:

| Criterion | RAG | Fine-tuning |
|---|---|---|
| Knowledge update frequency | Frequent (real-time possible) | Infrequent (expensive to retrain) |
| Domain adaptation | External corpus | Model weights updated |
| Cost | Low (no training) | High (GPU compute) |
| Transparency | High (can cite sources) | Low (knowledge in weights) |
| Setup complexity | Moderate | High |

For most enterprise use cases with dynamic knowledge bases, RAG is the preferred approach. Fine-tuning is better for changing the model's style, tone, or capabilities rather than its knowledge.

## Naive RAG vs Advanced RAG

**Naive RAG** uses the basic pipeline: embed → retrieve top-k → generate. It works well for simple single-hop questions but struggles with:
- Multi-hop reasoning requiring facts from multiple documents
- Questions needing numerical reasoning or aggregation
- Ambiguous queries with multiple valid interpretations

**Advanced RAG** introduces enhancements such as:
- **Query rewriting:** Transform the user query to be more retrieval-friendly
- **HyDE (Hypothetical Document Embeddings):** Generate a hypothetical answer first, then retrieve based on that
- **Re-ranking:** Use a cross-encoder reranker (e.g., Cohere Rerank) to reorder retrieved chunks by relevance
- **Multi-query retrieval:** Generate multiple query variants and merge results
- **Parent document retrieval:** Retrieve small chunks but return their parent documents for context

## Evaluating RAG Systems

Evaluation is critical because RAG systems have multiple failure modes:
- Poor retrieval (wrong chunks returned)
- Poor generation (LLM misuses the context)
- Combined failures

The RAGAS framework provides automated metrics for all components. Human evaluation and LLM-as-Judge methods complement automated metrics by catching subtle quality issues.

Key metrics:
- **Faithfulness:** Is the answer grounded in the retrieved context?
- **Answer Relevancy:** Does the answer address the question?
- **Context Precision:** Are the retrieved chunks actually relevant?
- **Context Recall:** Does the retrieved context contain the needed information?
