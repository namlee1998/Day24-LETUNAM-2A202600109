# RAGAS Metrics: Deep Dive

## Overview of RAGAS

RAGAS (Retrieval Augmented Generation Assessment) provides a suite of reference-free metrics for evaluating RAG systems. "Reference-free" means most metrics do not require manually created ground-truth answers — they use LLMs to assess quality directly.

This is important because creating high-quality ground-truth answers for large test sets is expensive and time-consuming. RAGAS trades perfect accuracy for scalability: it gives reasonable signal at the cost of LLM API calls rather than human labeler time.

## Faithfulness: Detecting Hallucination

### Definition

Faithfulness measures whether every factual claim in the answer is supported by the retrieved context. An answer with faithfulness = 1.0 makes no claims beyond what the context supports. An answer with faithfulness = 0.5 has half its claims unsupported (potential hallucinations).

### Computation

```
Faithfulness = (# claims supported by context) / (total # claims in answer)
```

Internal process:
1. The LLM extracts all factual statements from the answer as a list
2. For each statement, the LLM checks if it can be inferred from the context
3. The ratio of supported to total statements is the score

Example:
- Answer: "The bank was founded in 1990 and has 200 branches nationwide."
- Context contains: "ABC Bank was established in 1990."
- Context does NOT contain: "has 200 branches nationwide"
- Faithfulness: 1/2 = 0.50

### Common Failure Modes

- **Numerical hallucinations:** The LLM invents specific numbers not in the context
- **Date/time fabrications:** Events are dated incorrectly
- **Entity substitution:** The wrong entity is mentioned (different bank, different product)
- **Aggregation errors:** The LLM incorrectly summarizes statistics from the context

### Improving Low Faithfulness

1. Add explicit instruction: "Only state what is directly supported by the provided context."
2. Increase top-k to retrieve more context
3. Use a higher-capability LLM for generation
4. Add an output validator that double-checks claims against context

## Answer Relevancy: Measuring Focus

### Definition

Answer Relevancy measures how directly and completely the answer addresses the user's question. A high-relevancy answer focuses on what was asked. A low-relevancy answer is off-topic, tangential, or answers a different question.

### Computation (Reverse Question Generation)

1. Generate N hypothetical questions that the answer could be addressing (typically N=3)
2. Compute cosine similarity between each generated question and the original question
3. Answer Relevancy = mean cosine similarity across N generations

The intuition: if an answer is highly relevant to the question, hypothetical questions generated from the answer will resemble the original question.

Example:
- Original question: "What is the loan approval process?"
- Answer: "Our bank offers personal loans, home loans, and business loans."
- Generated hypothetical questions: "What types of loans does the bank offer?" (different!)
- Similarity to original: low → low answer relevancy

### Common Failure Modes

- **Topic drift:** The LLM starts answering correctly but drifts to related topics
- **Generic answers:** The LLM provides general banking information instead of the specific answer
- **Context stuffing:** The LLM quotes the entire context instead of extracting the relevant part

## Context Precision: Retrieval Noise

### Definition

Context Precision measures how precise the retrieved context is: what fraction of the retrieved chunks are actually relevant to answering the question? Low precision means the retriever is returning noisy, irrelevant chunks that dilute the useful context.

### Computation

Given retrieved chunks c1, c2, ..., ck and ground truth answer:
1. For each chunk, determine if it contains information relevant to the ground truth
2. Compute precision at each rank position
3. Context Precision = mean of precision@k values

### Why Precision Matters

Irrelevant chunks in the context cause several problems:
- They consume tokens (increasing cost)
- They distract the LLM, leading to lower answer quality
- They can introduce contradictory information if the irrelevant chunks are about a similar but different topic

### Improving Low Context Precision

1. Reduce top-k (retrieve fewer, better chunks)
2. Add a re-ranker to filter irrelevant chunks
3. Use hybrid search for queries with specific keywords
4. Improve chunk boundaries (better splitting strategy)

## Context Recall: Retrieval Coverage

### Definition

Context Recall measures whether the retrieved context contains all the information needed to answer the question correctly. Unlike precision (quality of what was retrieved), recall measures coverage (whether enough was retrieved).

Context Recall requires a ground-truth answer (unlike the other three metrics).

### Computation

1. Decompose the ground truth answer into individual claims
2. For each claim, check if it can be attributed to the retrieved context
3. Context Recall = (# claims supported by context) / (total # claims in ground truth)

### The Recall-Precision Tradeoff

Increasing top-k generally improves recall (more context retrieved) but reduces precision (more irrelevant chunks included). The optimal top-k depends on document structure and query type.

For simple single-hop questions: top-3 is usually sufficient
For multi-hop questions: top-5 to top-10 may be needed

Re-ranking enables high recall with high precision: retrieve top-50, rerank to top-5.

## Answer Correctness: The Composite Metric

Answer Correctness combines faithfulness and ground truth similarity. It is only applicable when ground truth answers are available.

```
Answer Correctness = 0.75 × F1(answer, ground_truth) + 0.25 × semantic_similarity
```

Where F1 is computed on statement-level overlap between answer and ground truth, and semantic similarity uses embedding cosine similarity.

## Interpreting RAGAS Scores Together

RAGAS metrics should be analyzed together, not in isolation:

| Pattern | Interpretation | Fix |
|---|---|---|
| Low Faithfulness, High Context Precision | Retriever is good but LLM hallucinates | Stricter system prompt, better LLM |
| High Faithfulness, Low Context Recall | LLM is faithful but misses key info | Increase top-k, better retrieval |
| Low Context Precision, Low Faithfulness | Noisy retrieval causing hallucination | Better retriever, re-ranker |
| Low Answer Relevancy, High Faithfulness | LLM answers accurately but off-topic | Better prompt to focus on question |
| All metrics low | Fundamental pipeline problem | Debug corpus quality, embeddings |

## Setting Thresholds

Acceptable thresholds depend on the application domain:

| Domain | Faithfulness | Answer Relevancy | Context Precision | Context Recall |
|---|---|---|---|---|
| Medical/Legal (high stakes) | ≥ 0.95 | ≥ 0.90 | ≥ 0.80 | ≥ 0.85 |
| Financial services | ≥ 0.85 | ≥ 0.80 | ≥ 0.70 | ≥ 0.75 |
| Customer support | ≥ 0.80 | ≥ 0.75 | ≥ 0.65 | ≥ 0.70 |
| Internal knowledge base | ≥ 0.75 | ≥ 0.70 | ≥ 0.60 | ≥ 0.65 |

These are guidelines; the right thresholds depend on the specific application's risk tolerance and user expectations.
