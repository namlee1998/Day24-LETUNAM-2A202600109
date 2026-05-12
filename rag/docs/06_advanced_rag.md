# Advanced RAG Techniques

## Limitations of Naive RAG

Naive RAG — embed, retrieve top-k, generate — is a good starting point but fails in several scenarios that matter for production:

1. **Multi-hop questions** require synthesizing information across multiple documents that individually may not appear relevant
2. **Temporal questions** require knowing which document version is most recent
3. **Aggregation questions** ("How many products does ABC Bank offer?") require counting or summarizing across many documents
4. **Ambiguous queries** may retrieve entirely wrong documents due to semantic mismatch

Advanced RAG techniques address these limitations through better indexing, retrieval, and generation strategies.

## Advanced Indexing Strategies

### Hierarchical Indexing

Store documents at multiple granularities: full document → sections → paragraphs → sentences. Retrieve at a fine granularity but return the parent context for generation.

```
Document: "ABC Bank Annual Report 2024" (10,000 words)
  Section: "Retail Banking Products" (1,500 words)
    Paragraph: "Savings accounts offer rates of..." (200 words) ← indexed for retrieval
```

When a paragraph is retrieved, its parent section (or full document summary) is also included in the prompt. This provides better context than isolated small chunks.

### Summary-Based Indexing

Generate summaries of each document and index both the summary and the original. Queries about document topics retrieve via the summary; questions about specific details retrieve via the original.

### Knowledge Graph RAG

Extract entities and relationships from documents to build a knowledge graph. Retrieve subgraphs relevant to the query rather than text chunks.

Advantage: Multi-hop queries become graph traversal problems, which are more reliable than sequential chunk retrieval. Microsoft's GraphRAG framework implements this approach.

## Advanced Retrieval Strategies

### Hybrid Search (Dense + Sparse)

Combine vector similarity search with BM25 keyword search using Reciprocal Rank Fusion (RRF):

```python
def hybrid_search(query, vector_db, bm25_index, k=5, alpha=0.5):
    dense_results = vector_db.similarity_search(query, k=k*2)
    sparse_results = bm25_index.retrieve(query, top_n=k*2)
    return rrf_fusion(dense_results, sparse_results, alpha=alpha, k=k)
```

The `alpha` parameter controls the balance between dense and sparse. alpha=1.0 is pure dense; alpha=0.0 is pure BM25.

Hybrid search outperforms either alone, especially for:
- Queries with specific terms (product codes, names)
- Short queries where semantics are ambiguous
- Domain-specific terminology not well-represented in general embeddings

### Re-ranking

A two-stage retrieval approach:
1. **First stage:** Fast ANN retrieval of top-50 candidates
2. **Second stage:** Precise cross-encoder reranker scores each candidate against the query, returning top-5

Cross-encoders (e.g., `cross-encoder/ms-marco-MiniLM-L-6-v2`, Cohere Rerank) see the query and candidate simultaneously, enabling finer relevance judgments than bi-encoder embeddings.

Cost trade-off: Reranking 50 documents takes ~100ms. Worth it when retrieval precision is the main bottleneck.

### Contextual Compression

Retrieved chunks often contain irrelevant sentences surrounding the relevant passage. Contextual compression strips irrelevant parts before passing to the LLM:

```python
from langchain.retrievers.document_compressors import LLMChainExtractor
from langchain.retrievers import ContextualCompressionRetriever

compressor = LLMChainExtractor.from_llm(llm)
compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=base_retriever
)
```

This reduces the context window usage and focuses the LLM on relevant information, but adds LLM call latency.

### Self-querying

Transform natural language queries into structured metadata filters:

User: "Show me documents about loan products from the last 6 months"
Self-query: `{"filter": {"date": {"$gte": "2024-11-01"}, "category": "loans"}, "query": "loan products"}`

Requires defining a schema for your metadata and using an LLM to parse queries into structured filters.

## CRAG (Corrective RAG)

CRAG addresses the case where retrieved documents are not actually relevant. The pipeline:

1. Retrieve candidate documents
2. Use an evaluator to score relevance: relevant / ambiguous / irrelevant
3. If irrelevant: fall back to web search
4. If ambiguous: decompose query, retrieve again
5. Filter and generate with refined context

The evaluator is typically a lightweight classifier or an LLM with a relevance prompt.

## Self-RAG

Self-RAG is a technique where the LLM itself decides:
1. Whether retrieval is needed (some questions don't need retrieval)
2. Whether retrieved documents are relevant (Critique tokens)
3. Whether the generated answer is supported by the retrieved context

This requires a specially fine-tuned model that generates special reflection tokens during inference.

## Agentic RAG

The most sophisticated paradigm combines RAG with an agent loop:

```
User question
→ Planning LLM: Decompose into sub-questions
→ For each sub-question:
    → Select tool (retrieval, calculator, code execution, web search)
    → Execute tool
    → Accumulate context
→ Synthesis LLM: Combine all sub-answers
→ Final answer
```

Frameworks like LangGraph and AutoGen support this pattern. Agentic RAG can handle complex reasoning tasks that naive RAG cannot, but introduces reliability challenges: agents can loop, fail mid-task, or accumulate errors across steps.

## Evaluation-Driven Improvement

Advanced RAG systems use continuous evaluation to drive systematic improvement. The feedback loop:

1. Run RAGAS evaluation on a sample of production queries
2. Identify failure clusters (multi-hop failures, poor retrieval, hallucinations)
3. Hypothesize root causes (chunking strategy, embedding model, top-k setting)
4. A/B test modifications with the evaluation pipeline as the arbiter
5. Deploy winning changes, repeat

This data-flywheel approach is how production teams progressively improve RAG quality without relying on intuition alone.
