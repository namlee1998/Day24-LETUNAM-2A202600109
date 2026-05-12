# Test Set Review Notes — Task A.1

**Reviewer:** [Your Name]
**Date:** 2026-05-12
**Reviewed:** 10 questions from testset_v1.csv

---

## Review Process

I manually reviewed 10 randomly selected questions from the generated test set to assess quality and made corrections where needed. The criteria for review:
1. Is the question grammatically correct and clear?
2. Is the question answerable from the document corpus?
3. Is the ground truth answer accurate and complete?
4. Is the evolution_type label correct?

---

## Reviewed Questions

### Q1 (simple) — Approved
**Original:** "What is the primary purpose of RAG in AI systems?"
**Ground truth:** Accurate — mentions combining LLMs with external retrieval.
**Decision:** Approved as-is.

### Q2 (simple) — Approved
**Original:** "What are the four stages of a typical RAG pipeline?"
**Ground truth:** Accurate.
**Decision:** Approved as-is.

### Q3 (reasoning) — **EDITED**
**Original:** "Why would a company choose RAG over fine-tuning for adding new knowledge to an LLM?"
**Ground truth (original):** "Because RAG is newer technology."
**Issue:** Ground truth was too vague and inaccurate.
**Corrected ground truth:** "A company would choose RAG over fine-tuning when knowledge needs to be updated frequently, because RAG accesses an external corpus at inference time without retraining. Additionally, RAG is significantly cheaper (no GPU training cost), provides transparency through source citations, and is faster to update (just add documents to the corpus)."
**Decision:** Ground truth corrected.

### Q4 (reasoning) — Approved
**Original:** "If faithfulness is 0.5, what does that indicate about the RAG system's outputs?"
**Ground truth:** Accurately states that half the claims are unsupported (potential hallucinations).
**Decision:** Approved.

### Q5 (multi_context) — **EDITED**
**Original:** "Compare the advantages and disadvantages of FAISS versus Pinecone for production RAG deployment."
**Ground truth (original):** "FAISS is faster." 
**Issue:** Incomplete — misses key trade-offs.
**Corrected ground truth:** "FAISS is open-source, extremely fast, and suitable for single-node prototyping but lacks built-in persistence, metadata filtering, and multi-tenant support. Pinecone is a managed cloud service that offers horizontal scaling, real-time updates, and no infrastructure management, but introduces vendor lock-in and higher cost at scale."
**Decision:** Ground truth corrected.

### Q6 (simple) — Approved
**Original:** "What is the difference between cosine similarity and Euclidean distance for vector search?"
**Ground truth:** Accurate.
**Decision:** Approved.

### Q7 (reasoning) — Approved
**Original:** "How does swap-and-average mitigate position bias in LLM-as-Judge evaluation?"
**Ground truth:** Correctly explains running each pair twice with reversed order.
**Decision:** Approved.

### Q8 (multi_context) — Approved
**Original:** "What combination of techniques would best address both low context precision and low faithfulness in a RAG system?"
**Ground truth:** Accurate — mentions re-ranking + stricter generation prompt.
**Decision:** Approved.

### Q9 (simple) — **EDITED**
**Original:** "Wot is the HNSW algorithm used for?"
**Issue:** Typo ("Wot" instead of "What").
**Corrected question:** "What is the HNSW algorithm used for?"
**Decision:** Typo corrected.

### Q10 (reasoning) — Approved
**Original:** "Why is Cohen's kappa a better measure than raw accuracy for evaluating judge reliability?"
**Ground truth:** Accurately explains correction for chance agreement.
**Decision:** Approved.

---

## Summary

| # Questions Reviewed | # Approved | # Edited |
|---|---|---|
| 10 | 7 | 3 |

**Edits made:**
- Q3: Ground truth corrected (was too vague)
- Q5: Ground truth expanded (was incomplete)
- Q9: Question typo fixed ("Wot" → "What")

**Overall quality assessment:** Test set quality is acceptable. The main issue was ground truth completeness for reasoning and multi-context questions where the LLM-generated ground truth was sometimes too brief. For production use, I would recommend reviewing a larger sample (20-30%) and potentially rerunning generation for multi-context questions.
