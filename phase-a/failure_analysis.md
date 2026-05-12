# Failure Cluster Analysis
Total questions evaluated: 51
Bottom 10 questions (lowest average RAGAS score):
## Bottom 10 Questions
| # | Question (truncated) | Type | F | AR | CP | CR | Avg | Cluster |
|---|---|---|---|---|---|---|---|---|
| 1 | What is JSON and how is it used in prompt engineer... | unknown | 0.00 | 0.19 | 0.00 | 0.00 | 0.05 | C1 |
| 2 | What is the significance of ABC Bank in the contex... | unknown | 0.00 | 0.18 | 0.00 | 0.50 | 0.17 | C1 |
| 3 | What RAGAS metrics are important for production de... | unknown | 0.00 | 0.19 | 0.50 | 0.00 | 0.17 | C1 |
| 4 | How do I use python for hyde_retrieve in RAG syste... | unknown | 0.00 | 0.10 | 1.00 | 0.00 | 0.27 | C2 |
| 5 | Wht are the data requirments for fine-tuning langu... | unknown | 0.00 | 0.18 | 1.00 | 0.00 | 0.30 | ? |
| 6 | How does the embedding process in the Retrieval-Au... | unknown | 0.00 | 0.25 | 1.00 | 0.00 | 0.31 | ? |
| 7 | How does the concept of context recall relate to t... | unknown | 0.00 | 0.17 | 1.00 | 0.25 | 0.36 | ? |
| 8 | What are the production deployment considerations ... | unknown | 0.00 | 0.25 | 1.00 | 0.25 | 0.37 | ? |
| 9 | What is Colang and how does it relate to conversat... | unknown | 0.00 | 0.12 | 1.00 | 0.50 | 0.40 | ? |
| 10 | How does the concept of context recall relate to t... | unknown | 0.00 | 0.24 | 1.00 | 0.40 | 0.41 | ? |

## Clusters Identified

### Cluster C1: Retrieval Noise — Irrelevant Context
**Pattern:** Low context_precision: retrieved chunks contain irrelevant content.

**Example questions:**
- "What is JSON and how is it used in prompt engineering for RAG systems?"
- "What is the significance of ABC Bank in the context of RAGAS metrics?"
- "What RAGAS metrics are important for production deployment considerations in evaluating retrieval sy"

**Root cause:** Retriever (top-k=3) returns semantically similar but topically wrong chunks.

**Proposed fix:** Increase top-k to 5, add a cross-encoder re-ranker (Cohere Rerank or cross-encoder/ms-marco-MiniLM), or use hybrid BM25+vector search for keyword-specific queries.

### Cluster C2: Incomplete Retrieval — Missing Evidence
**Pattern:** Low context_recall: key facts needed to answer are not retrieved.

**Example questions:**
- "What is JSON and how is it used in prompt engineering for RAG systems?"
- "What RAGAS metrics are important for production deployment considerations in evaluating retrieval sy"
- "How do I use python for hyde_retrieve in RAG systems?"

**Root cause:** Multi-hop questions require facts from 2+ documents; top-k=3 is insufficient to cover all needed facts.

**Proposed fix:** Increase top-k to 7 for complex questions, implement query decomposition for multi-hop questions, or use parent-document retrieval to return full sections instead of isolated chunks.

### Cluster C3: Hallucination — Unsupported Claims
**Pattern:** Low faithfulness: answer introduces claims not grounded in retrieved context.

**Example questions:**
- "What is JSON and how is it used in prompt engineering for RAG systems?"
- "What is the significance of ABC Bank in the context of RAGAS metrics?"
- "What RAGAS metrics are important for production deployment considerations in evaluating retrieval sy"

**Root cause:** LLM extrapolates beyond context when context is insufficient, especially for numerical or date-specific questions.

**Proposed fix:** Add explicit instruction: 'Only state what is directly supported by the context. If unsure, say I don't have enough information.' Switch to a higher-capability model for high-stakes questions.

## Summary of Findings
- **3 distinct failure clusters** identified
- Highest impact fix: improve retrieval (re-ranking + top-k increase) addresses C1 and C2
- Secondary fix: tighten generation prompt to reduce hallucination (C3)
