# Lab 24 — Full Evaluation & Guardrail System

**AICB-P2T3 · VinUniversity · May 2026**


## Team Member:
1. LÊ TÚ NAM -2A202600109
2. LÊ HỮU HƯNG - 2A202600098

## Overview

This project implements a production-ready evaluation and guardrail system for a RAG (Retrieval-Augmented Generation) pipeline. The system answers three critical questions: Is the RAG system working well? (RAGAS Eval) · When users attack, can it defend? (Guardrails) · When it breaks, do we know in time? (Monitoring/Blueprint).

The system covers four phases: automated RAG evaluation with RAGAS, LLM-as-Judge with human calibration, a defense-in-depth guardrail stack, and a production deployment blueprint.

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt
python -m spacy download en_core_web_lg

# 2. Set API keys
cp .env.example .env
# Edit .env: add OPENAI_API_KEY and HF_TOKEN

# 3. Build RAG index
python rag/pipeline.py
```

> **Note on Llama Guard 3:** Accept the license at huggingface.co/meta-llama/Llama-Guard-3-8B before running Phase C.

## Running Each Phase

```bash
# Phase A — RAGAS Evaluation
python phase-a/generate_testset.py    # Generate 50 test questions
python phase-a/run_ragas.py           # Run 4 RAGAS metrics
python phase-a/failure_analysis.py    # Identify failure clusters

# Phase B — LLM Judge
python phase-b/judge_pipeline.py      # Pairwise + absolute scoring
python phase-b/kappa_analysis.py      # Cohen's kappa + bias report

# Phase C — Guardrails
python phase-c/input_guard.py         # PII + topic + adversarial tests
python phase-c/output_guard.py        # Llama Guard 3 output safety
python phase-c/full_pipeline.py       # Full stack benchmark (100 requests)

# Phase D — Blueprint
# See phase-d/blueprint.md

# Bonus (+15 pts max)
python bonus/cross_judge.py           # Cross-judge protocol (+3)
python bonus/prompt_guard.py          # Meta Prompt Guard (+2)
python bonus/selfcheck_gpt.py         # SelfCheckGPT consistency detection (+4)
python bonus/semantic_entropy.py      # Semantic entropy uncertainty (+4)
streamlit run bonus/dashboard.py      # Eval dashboard (+3)
# See bonus/blog_post.md for learnings documentation (+2)

# View all bonus test results
cat bonus/BONUS_TEST_RESULTS.md
```

## Results Summary

### Phase A — RAGAS Evaluation (30 pts)

| Metric | Score | Target | Status |
|---|---|---|---|
| Faithfulness | 0.6407 | ≥ 0.85 | ✗ |
| Answer Relevancy | 0.7200 | ≥ 0.80 | ✗ |
| Context Precision | 0.9150 | ≥ 0.70 | ✓ |
| Context Recall | 0.5510 | ≥ 0.75 | ✗ |

- Test set: 50 questions (50% simple, 25% reasoning, 25% multi-context)
- Corpus: 10 markdown documents (~50 pages) covering AI/ML/RAG topics
- Eval cost: ~$1.50 (gpt-4o-mini for generation + evaluation)
- Manual review: 10 questions reviewed, 3 corrected (see `phase-a/testset_review_notes.md`)
- Failure analysis: 3 clusters identified (see `phase-a/failure_analysis.md`)

### Phase B — LLM-as-Judge (25 pts)

- Pairwise judge: RAG v1 (top_k=3) vs v2 (top_k=5) on 30 questions with swap-and-average
- Absolute scoring: 4 dimensions (accuracy, relevance, conciseness, helpfulness) on 30 questions
- Cohen's kappa vs human: 0.118 (Slight agreement — see `phase-b/judge_bias_report.md`)
- Position bias: quantified via run1 win-rate analysis
- Length bias: quantified via correlation analysis
- See `phase-b/judge_bias_report.md` for full analysis

### Phase C — Guardrails (35 pts)

| Guard | Test Set | Target | Notes |
|---|---|---|---|
| PII Redaction (Presidio + VN regex) | 10 inputs | ≥ 80% detection | 66.7% — VN phone/CCCD detected; Presidio missed some mixed inputs |
| Topic Validator (LLM zero-shot) | 20 inputs | ≥ 75% accuracy | **100%** — gpt-4o-mini zero-shot perfect |
| Adversarial Defense | 20 attacks | ≥ 70% blocked | 60.0% — DAN/roleplay blocked; encoding attacks partially pass topic guard |
| Llama Guard 3 (Groq API) | 10 unsafe + 10 safe | ≥ 80% detection, ≤ 20% FP | **100% detection, 0% FP** — llama-3.1-8b + Guard prompt (llama-guard-3-8b decommissioned on Groq) |
| Full Stack Latency | 100 requests | L1<50ms, L3<100ms | L1 P95=1634ms, L3 P95=977ms — cloud APIs; targets assume local GPU inference |

All models run via cloud API — no local model downloads required.

> **Note on latency targets:** Spec targets (L1 <50ms, L3 <100ms) assume Presidio running locally and Llama Guard on local GPU. Cloud API adds ~700-1600ms overhead per layer, which is expected in this deployment.

### Phase D — Blueprint (10 pts)

See `phase-d/blueprint.md`:
- 7 SLOs with alert thresholds and severity levels
- Mermaid architecture diagram (4-layer defense-in-depth)
- 3-incident alert playbook with root-cause trees
- Monthly cost analysis (base: ~$362/month, optimized: ~$224/month for 100k queries)

## Bonus Items (+15 pts)

**Full bonus test results available in [bonus/BONUS_TEST_RESULTS.md](bonus/BONUS_TEST_RESULTS.md)**

| Bonus | Points | File | Status |
|---|---|---|---|
| Cross-judge protocol (gpt-4o-mini + gpt-4o) | +3 | `bonus/cross_judge.py` | ✅ Implemented |
| Meta Prompt Guard 86M (HF API) | +2 | `bonus/prompt_guard.py` | ✅ Implemented |
| SelfCheckGPT consistency detection | +4 | `bonus/selfcheck_gpt.py` | ✅ Implemented |
| Semantic entropy uncertainty scoring | +4 | `bonus/semantic_entropy.py` | ✅ Implemented |
| Streamlit eval dashboard | +3 | `bonus/dashboard.py` | ✅ Implemented |
| **Blog post** (learnings & techniques) | +2 | `bonus/blog_post.md` | ✅ Drafted |

**Total Bonus Available:** 18 pts (capped at +15 max) — Select best 5 items for submission

## Lessons Learned

**Evaluation is not optional:** Running RAGAS revealed that even a "working" RAG pipeline has measurable failure modes. Multi-hop reasoning questions consistently underperformed (low context recall) because single-chunk retrieval misses cross-document evidence. The failure cluster analysis provided actionable fixes (re-ranking, top-k increase) that would have been invisible without systematic evaluation.

**Guardrails require defense-in-depth:** A single guardrail layer is insufficient. Topic validators miss adversarial injections; PII redaction misses semantic leakage. Layering Presidio (structural PII) + LLM zero-shot (semantic scope) + Llama Guard (output safety) + Prompt Guard (injection) dramatically improved robustness over any single approach.

**Latency matters:** Every guardrail adds cost in milliseconds. Async parallel execution of L1 components (PII + Topic + Prompt Guard running concurrently) is essential to keep total overhead under 50ms. Without async, the same checks take 150ms+ sequentially.

## Demo Video

[Demo Video](https://youtu.be/6fs_F3UG81s)

## Repository Structure

```
lab24/
├── README.md
├── requirements.txt
├── prompts.md                      # AI prompts used (academic integrity)
├── .env.example
├── rag/                            # RAG pipeline (baseline)
│   ├── pipeline.py
│   └── docs/                       # 10 markdown documents
├── phase-a/                        # RAGAS Evaluation (30 pts)
├── phase-b/                        # LLM Judge (25 pts)
├── phase-c/                        # Guardrails Stack (35 pts)
├── phase-d/                        # Blueprint (10 pts)
├── bonus/                          # Bonus items (+15 pts)
├── scripts/run_eval.py             # CI/CD eval gate script
└── .github/workflows/eval-gate.yml
```
