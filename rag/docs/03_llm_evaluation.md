# LLM Evaluation: Measuring What Actually Matters

## The Evaluation Problem

Evaluating LLM outputs is fundamentally harder than evaluating traditional software. A sorting algorithm either sorts correctly or it doesn't. An LLM answer might be factually accurate, partially correct, verbose, too brief, helpful to one user and confusing to another — simultaneously.

Traditional NLP metrics like BLEU and ROUGE compare generated text to reference text word-by-word. They fail for LLM evaluation because:
- A question can have multiple equally valid answers
- Paraphrasing and synonyms score poorly despite semantic equivalence
- Length and stylistic differences dominate the score

Modern LLM evaluation relies on three approaches: automated frameworks (RAGAS, DeepEval), LLM-as-Judge, and human evaluation.

## RAGAS: Automated RAG Evaluation

RAGAS (Retrieval Augmented Generation Assessment) is a framework that evaluates RAG pipelines without requiring manually labeled reference answers for most metrics.

### Core Metrics

**Faithfulness** measures whether the answer is supported by the retrieved context. An unfaithful answer introduces claims not present in the context — a hallucination. RAGAS computes faithfulness by:
1. Extracting a list of factual statements from the answer
2. Checking each statement against the context using an LLM
3. Faithfulness = (supported statements) / (total statements)

Target: ≥ 0.85. Below 0.75 indicates systematic hallucination.

**Answer Relevancy** measures whether the answer directly addresses the question. A relevant answer should not include tangential information. RAGAS computes this by:
1. Generating several hypothetical questions that the answer could answer
2. Measuring cosine similarity between those generated questions and the original question
3. Higher similarity = more relevant

Target: ≥ 0.80.

**Context Precision** measures the signal-to-noise ratio of retrieved chunks: are the retrieved chunks actually useful for answering the question? Computed by ranking retrieved chunks and checking which ones are actually relevant to the ground truth.

Target: ≥ 0.70.

**Context Recall** measures whether all necessary information for the answer was retrieved. Requires a reference answer (ground truth). It checks whether each sentence in the ground truth can be attributed to the retrieved context.

Target: ≥ 0.75.

### Test Set Generation

RAGAS includes a TestsetGenerator that synthesizes evaluation questions from a document corpus. It generates three types:

- **Simple questions:** Answered by a single document chunk. "What is the capital of Vietnam?"
- **Reasoning questions:** Require multi-step inference. "Given the inflation rate and interest rate trend, what would you expect to happen to bond prices?"
- **Multi-context questions:** Require combining information from multiple documents. "How does the loan approval process differ between retail and corporate banking?"

A balanced test set should have all three types to stress-test different RAG components.

### Limitations of RAGAS

RAGAS is not a silver bullet:
- It uses LLMs internally to evaluate, introducing its own bias and cost
- Faithfulness can give false positives if the context itself contains errors
- Context Recall requires reference answers, which may not always be available
- Scores can vary between runs due to LLM stochasticity

Despite these limitations, RAGAS provides a strong automated signal that correlates well with human judgment for most RAG quality dimensions.

## LLM-as-Judge

LLM-as-Judge uses a powerful LLM (typically GPT-4 or Claude) to evaluate the quality of other LLM outputs. This approach is flexible — any quality dimension can be defined in a rubric.

### Types of LLM Judgment

**Absolute scoring:** The judge scores a single answer on a numeric scale (e.g., 1-5) for each dimension. Provides granular feedback but requires careful rubric design.

**Pairwise comparison:** The judge receives two answers (A and B) and picks the better one. More reliable than absolute scoring because relative judgments are easier than absolute ones. Used by Chatbot Arena (LMSYS) for model ranking.

**Reference-based:** The judge compares the answer against a gold-standard reference. Used when ground truth is available.

### Biases in LLM Judgment

LLM judges exhibit systematic biases that can invalidate results:

**Position bias:** The judge tends to prefer whichever answer appears first (or second, depending on the model). In pairwise comparisons, this means the "winner" may depend on presentation order rather than quality.

*Mitigation:* Swap-and-average — run each pair twice with the order reversed. Only declare a winner if both runs agree.

**Length bias:** LLMs tend to prefer longer, more verbose answers, associating length with thoroughness. This can penalize concise but accurate answers.

*Mitigation:* Explicitly instruct the judge to value conciseness. Track length correlation in bias analysis.

**Self-enhancement bias:** LLMs tend to prefer outputs from models in the same family. GPT-4 may favor GPT-3.5 outputs over Claude outputs even when quality is equivalent.

*Mitigation:* Use a diverse set of judge models and aggregate.

**Verbosity/formatting bias:** The judge may prefer well-formatted answers (bullet points, headers) over plain prose, independent of content quality.

### Cohen's Kappa for Calibration

Human calibration is essential to validate that an LLM judge aligns with human judgment. Cohen's kappa (κ) measures inter-rater agreement beyond chance:

- κ < 0: Worse than chance (systematic disagreement)
- 0 ≤ κ < 0.2: Slight agreement
- 0.2 ≤ κ < 0.4: Fair agreement
- 0.4 ≤ κ < 0.6: Moderate agreement
- 0.6 ≤ κ < 0.8: Substantial agreement (production-ready threshold)
- κ ≥ 0.8: Almost perfect agreement

A kappa below 0.6 suggests the judge is not reliable enough for automated production use.

## Human Evaluation

Human evaluation remains the gold standard but is expensive and slow. It is most valuable for:
- Calibrating automated metrics (as above)
- Evaluating subjective qualities like tone, clarity, and cultural appropriateness
- Catching systematic failures that automated metrics miss

Best practices for human evaluation:
- Use multiple raters per item (minimum 3) to account for individual variation
- Provide clear annotation guidelines with examples
- Measure inter-annotator agreement before using the data
- Randomly sample from all query types, not just easy ones

## Continuous Evaluation in Production

Production RAG systems should run continuous evaluation on a sample of live traffic:

1. **Sampling strategy:** Evaluate 1-5% of queries randomly, plus 100% of flagged/escalated queries
2. **Metric tracking:** Track rolling averages with statistical process control (SPC) charts to detect degradation
3. **Alerting:** Set up alerts when metrics drop below thresholds for sustained periods
4. **Root cause analysis:** When metrics degrade, distinguish retrieval failures (low context recall) from generation failures (low faithfulness)

The CI/CD integration (GitHub Actions eval gate) prevents deploying code changes that degrade RAG quality below defined thresholds.
