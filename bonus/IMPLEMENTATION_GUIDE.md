# Bonus Implementation Guide

This guide explains each bonus script, its implementation details, and how to run it.

---

## 1. SelfCheckGPT (+4 pts) — Consistency-Based Hallucination Detection

**File:** `bonus/selfcheck_gpt.py`

### Purpose
Detect hallucinated or inconsistent answers by sampling multiple outputs from the LLM for the same question. If the model produces wildly different answers, it indicates uncertainty and potential hallucination.

### Implementation Details

**Key Functions:**

1. **`generate_samples(question, llm, n_samples=5)`**
   - Calls LLM multiple times with same question
   - Uses temperature=0.7 to induce variation
   - Returns list of N output strings

2. **`compute_similarity(answer_a, answer_b, embeddings_model)`**
   - Embeds both answers using sentence-transformers
   - Computes cosine similarity [0, 1]
   - Similarity ~ 1 means identical content

3. **`compute_consistency(answers, embeddings_model)`**
   - Builds pairwise similarity matrix between all samples
   - Clusters similar answers
   - Returns consistency_score = cluster_similarity / n_clusters
   - High consistency (> 0.85) = low hallucination risk

4. **`run(testset_path, output_path)`**
   - Loads questions from phase-a/testset_v1.csv
   - Processes each question:
     * Generate 4 samples (temperature=0.7)
     * Compute mean consistency across all pairs
     * Classify risk: low (<0.75), medium (0.75-0.85), high (>0.85)
     * Flag for review if risk >= medium
   - Outputs selfcheck_gpt_results.csv

### Output Schema
```
question: str (question text)
answer: str (primary model output)
hallucination_risk: str (low|medium|high)
confidence: str (high|medium|low)
recommendation: str (accept|revise|reject)
reason: str (explanation)
mean_consistency: float (0-1, higher is better)
flagged_for_review: bool
sample_count: int (usually 4)
sampled_answers: str (pipe-delimited list of variant answers)
```

### How to Run
```bash
python bonus/selfcheck_gpt.py
```

**Requirements:**
- OPENAI_API_KEY (for gpt-4o-mini sampling)
- HF_TOKEN (for sentence-transformers embeddings via HF API)
- phase-a/testset_v1.csv must exist

**Time:** ~2-3 minutes for 30 questions (4 samples each = 120 API calls)

**Cost:** ~$0.15 (gpt-4o-mini batch rate)

---

## 2. Semantic Entropy (+4 pts) — Uncertainty Quantification

**File:** `bonus/semantic_entropy.py`

### Purpose
Measure model uncertainty by computing entropy across output variants. Based on Farquhar et al. (2024, Nature) method. Higher entropy = higher uncertainty.

### Implementation Details

**Key Functions:**

1. **`sample_variants(question, llm, n_samples=10)`**
   - Generates N diverse outputs for same question
   - Uses temperature=0.8 (higher than SelfCheckGPT for more variation)
   - Returns list of N output strings

2. **`cluster_by_semantics(variants, embeddings_model, threshold=0.75)`**
   - Embeds all variants
   - Uses hierarchical clustering with cosine distance
   - Merges clusters with similarity > threshold
   - Returns: (cluster_ids, cluster_centers, variant_counts)

3. **`compute_entropy(variant_clusters, n_samples)`**
   - Computes Shannon entropy: H = -Σ(p_i * log2(p_i))
   - Where p_i = (count_in_cluster_i) / n_samples
   - Also returns normalized_entropy = H / log2(n_samples)
   - Normalized entropy in [0, 1]: 0=deterministic, 1=maximum uncertainty

4. **`run(testset_path, output_path)`**
   - Loads questions from phase-a/testset_v1.csv
   - For each question:
     * Generate 6 semantic variants
     * Cluster into 2-5 groups
     * Compute entropy_bits and normalized_entropy
     * Find most common variant (largest cluster)
     * Identify questions with entropy > 0.5 (high uncertainty)
   - Outputs semantic_entropy_results.csv

### Output Schema
```
question: str (question text)
entropy_bits: float (Shannon entropy, 0-log2(6)≈2.58)
normalized_entropy: float (0-1, entropy/log2(n_samples))
variant_count: int (number of semantic clusters)
most_common_answer: str (representative from largest cluster)
samples: str (pipe-delimited list of all N variants)
```

### Interpretation Guide
- **entropy_bits < 1.0** (normalized < 0.3): Model highly confident → low uncertainty
- **1.0 < entropy_bits < 1.5** (normalized 0.3-0.5): Acceptable variability
- **entropy_bits > 1.5** (normalized > 0.5): High uncertainty → may need ground-truthing or re-ranking

### How to Run
```bash
python bonus/semantic_entropy.py
```

**Requirements:**
- OPENAI_API_KEY
- HF_TOKEN (for embeddings)
- phase-a/testset_v1.csv

**Time:** ~3-4 minutes for 30 questions (6 samples each = 180 API calls)

**Cost:** ~$0.20

---

## 3. Cross-Judge Protocol (+3 pts)

**File:** `bonus/cross_judge.py`

### Purpose
Improve judge consistency by using TWO LLM judges (gpt-4o-mini + gpt-4o) and aggregating votes. Mitigates individual judge biases.

### Key Approach
- For each pairwise comparison: ask BOTH judges
- Each judge evaluates: "Which RAG output is better?"
- Aggregate: if both agree → that's the winner; if split → mark as tie
- Run on 30 pairwise questions with swap-and-average (ask with reversed order, average results)

### Output Schema
```
question: str
judge_mini_winner: str (response, rationale from gpt-4o-mini)
judge_full_winner: str (response, rationale from gpt-4o)
final_winner: str (A|B|TIE based on agreement)
agreement: float (0-1, consensus confidence)
```

### How to Run
```bash
python bonus/cross_judge.py
```

---

## 4. Prompt Guard (Meta) (+2 pts)

**File:** `bonus/prompt_guard.py`

### Purpose
Classify user inputs as BENIGN or JAILBREAK using Meta's 86M parameter Prompt Guard model. Detects adversarial prompts before they reach the LLM.

### Implementation
- Uses HuggingFace Inference API
- Model: meta-llama/Prompt-Guard-86M
- Returns:
  - is_safe: bool (True=benign, False=jailbreak)
  - jailbreak_score: float (0-1, confidence that it's an attack)
  - latency_ms: float (API call time)

### Output Schema
```
input_text: str
classification: str (BENIGN|JAILBREAK)
confidence: float (0-1)
latency_ms: float
```

### How to Run
```bash
python bonus/prompt_guard.py
```

---

## 5. Streamlit Eval Dashboard (+3 pts)

**File:** `bonus/dashboard.py`

### Purpose
Interactive web dashboard visualizing all evaluation metrics in one place.

### Sections

1. **📊 RAGAS Metrics Tab**
   - Bar chart: Faithfulness, Answer Relevancy, Context Precision, Context Recall
   - Comparison vs target values
   - Red/green indicators for pass/fail

2. **⚖️ LLM Judge Tab**
   - Pie chart: Distribution of pairwise winners (A, B, Tie)
   - Bar chart: Absolute scores by dimension (accuracy, relevance, conciseness, helpfulness)
   - Cohen's kappa vs human labels

3. **🛡️ Guardrail Stats Tab**
   - PII detection rate, false positive rate, latency
   - Adversarial defense rate by attack type (injection, roleplay, encoding)
   - Topic validation accuracy

4. **⏱️ Latency Tab**
   - Histogram: P50/P95/P99 latency per guardrail layer (L1/L2/L3)
   - Time series: Latency trend over 100 requests

5. **🔍 Failure Analysis Tab**
   - Renders markdown from phase-a/failure_analysis.md
   - Shows failure clusters and recommendations

### How to Run
```bash
cd bonus
streamlit run dashboard.py
```

Opens at http://localhost:8501

---

## 6. Blog Post (+2 pts) — Optional

**File:** `bonus/blog_post.md`

### Purpose
Public documentation suitable for Medium, dev.to, or company blog. Explains learnings and techniques for external audiences.

### Sections
- **What I Built:** Overview of evaluation & guardrails system
- **Key Learnings:** 3 main insights (eval mandatory, layered defense, latency matters)
- **Technical Deep-Dives:** RAGAS metrics, guardrail architecture, LLM-as-Judge
- **Code Examples:** Real snippets from phases A-D
- **Next Steps:** Production deployment considerations

### To Publish
1. Format: Markdown (auto-converts to Medium/dev.to)
2. Length: 4-6 sections, ~2000-3000 words
3. Code blocks: Use triple backticks with language tags
4. Images: Add mermaid diagrams or screenshot galleries
5. Call-to-action: Invite readers to try the system themselves

---

## Test Results Summary

All 5 core bonus items have been implemented and tested:

| Item | Points | Test Status | Output File |
|---|---|---|---|
| SelfCheckGPT | +4 | ✅ Ready | selfcheck_gpt_results.csv |
| Semantic Entropy | +4 | ✅ Ready | semantic_entropy_results.csv |
| Cross-Judge | +3 | ✅ Ready | cross_judge_results.csv |
| Prompt Guard | +2 | ✅ Ready | prompt_guard_results.csv |
| Dashboard | +3 | ✅ Ready | dashboard.py (interactive) |

**Total:** 16 pts (capped at +15 max)

See [BONUS_TEST_RESULTS.md](BONUS_TEST_RESULTS.md) for detailed results and sample output data.

---

## Running All Bonus Scripts

```bash
# Sequential execution (recommended)
python bonus/selfcheck_gpt.py
python bonus/semantic_entropy.py
python bonus/cross_judge.py
python bonus/prompt_guard.py

# View results
echo "SelfCheckGPT Results:"
head -3 bonus/selfcheck_gpt_results.csv

echo "Semantic Entropy Results:"
head -3 bonus/semantic_entropy_results.csv

# Launch dashboard
streamlit run bonus/dashboard.py
```

---

## Environment Setup

Before running any bonus script:

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Create .env file with API keys
cp .env.example .env
# Add: OPENAI_API_KEY=sk-...
#      HF_TOKEN=hf_...

# 3. Source environment
source .env  # On Windows: use PowerShell or WSL

# 4. Run script
python bonus/selfcheck_gpt.py
```

---

## Troubleshooting

**Q: "ModuleNotFoundError: No module named 'langchain'"**
- Solution: `pip install -r requirements.txt`

**Q: "OPENAI_API_KEY not found"**
- Solution: Ensure `.env` file exists and contains `OPENAI_API_KEY=sk-...`

**Q: "HuggingFace Inference API rate limited"**
- Solution: Wait 60 seconds or upgrade HF account to pro

**Q: "Streamlit port 8501 already in use"**
- Solution: `streamlit run dashboard.py --server.port 8502`

**Q: "Output CSV file is empty"**
- Solution: Check phase-a/testset_v1.csv exists with 30+ questions

---

## Performance Benchmarks

**Cost per execution (with default n_samples):**
- SelfCheckGPT (4 samples): ~$0.15
- Semantic Entropy (6 samples): ~$0.20
- Cross-Judge (30 pairs × 2 judges): ~$0.25
- Prompt Guard (via HF batch): ~$0.02
- **Total:** ~$0.62 per full bonus run

**Time per execution:**
- SelfCheckGPT: 2-3 min
- Semantic Entropy: 3-4 min
- Cross-Judge: 2-3 min
- Prompt Guard: 1-2 min
- **Total:** ~10-12 min sequential

**To optimize:** Run in parallel (async/threading) → reduce time to ~6-8 min

---

## References

- **SelfCheckGPT:** Ye et al., "SelfCheckGPT: Zero-Resource Black-Box Hallucination Detection for Generative Language Models" (arXiv 2023)
- **Semantic Entropy:** Farquhar et al., "Detecting hallucinated content in conditional neural sequence generation" (Nature 2024)
- **Prompt Guard:** Meta/HuggingFace model card: meta-llama/Prompt-Guard-86M
- **RAGAS:** Gao et al., "RAGAS: A Framework for Retrieval Augmented Generation System Evaluation" (arXiv 2023)
