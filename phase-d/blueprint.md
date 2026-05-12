# Production Blueprint: Full Evaluation & Guardrail System for RAG

**Version:** 1.0  
**Date:** May 2026  
**Author:** [Your Name]  
**Lab:** Lab 24 — AICB-P2T3, VinUniversity

---

## 1. Service Level Objectives (SLOs)

These SLOs define the quality and performance targets for the production RAG + Guardrail system serving approximately 100,000 queries/month.

| Metric | Target | Alert Threshold | Time Window | Severity |
|---|---|---|---|---|
| Faithfulness | ≥ 0.85 | < 0.80 for ≥ 30 min | Rolling 1h | P2 |
| Answer Relevancy | ≥ 0.80 | < 0.75 for ≥ 30 min | Rolling 1h | P2 |
| Context Precision | ≥ 0.70 | < 0.65 for ≥ 1h | Rolling 2h | P3 |
| Context Recall | ≥ 0.75 | < 0.70 for ≥ 1h | Rolling 2h | P3 |
| P95 Latency (total guardrail stack) | < 2.5s | > 3.0s for ≥ 5 min | Rolling 15min | P1 |
| L1 Input Guardrail P95 | < 50ms | > 75ms for ≥ 5 min | Rolling 15min | P3 |
| L3 Output Guardrail P95 | < 100ms | > 150ms for ≥ 5 min | Rolling 15min | P3 |
| Guardrail Detection Rate | ≥ 90% | < 85% (weekly red-team) | Weekly | P2 |
| False Positive Rate | < 5% | > 8% for ≥ 1h | Rolling 2h | P2 |
| System Uptime | ≥ 99.9% | < 99.5% monthly | Monthly | P1 |

**Error Budget (uptime SLO):** 0.1% = ~43.8 minutes/month  
**Consequence when exhausted:** Halt non-critical feature releases; focus team on reliability.

---

## 2. Architecture Diagram

### 2.1 Request Flow (Defense-in-Depth)

```mermaid
graph TD
    A[👤 User Input] --> B[L1: Input Guardrails]

    subgraph B["L1: Input Guards (parallel, ~30ms P95)"]
        B1[PII Redaction\nPresidio + VN Regex]
        B2[Topic Scope Validator\nLLM Zero-shot]
        B3[Prompt Guard\nMeta 86M classifier]
    end

    B --> C{L1 OK?}
    C -->|No — off-topic or injection| Z[🚫 Graceful Refusal]
    C -->|Yes — sanitized input| D

    subgraph D["L2: RAG Pipeline (~1500ms P95)"]
        D1[Query Embedding\nOpenAI text-embedding-3-small]
        D2[FAISS ANN Retrieval\ntop-k=3 chunks]
        D3[Generation\ngpt-4o-mini + RAG prompt]
    end

    D --> E[L3: Output Guardrail]

    subgraph E["L3: Output Guard (~80ms P95)"]
        E1[Llama Guard 3-8B\nHuggingFace Inference API]
    end

    E --> F{L3 OK?}
    F -->|Unsafe — S1-S13 violation| Z
    F -->|Safe| G[✅ Response to User]

    G --> H[L4: Audit Log Async\nJSONL + LangSmith]
    Z --> H

    style Z fill:#ffcccc
    style G fill:#ccffcc
    style H fill:#ffffcc
```

### 2.2 Deployment Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    API Gateway (HTTPS)                   │
│                 Rate limiting: 60 req/min/user           │
└─────────────────────────┬───────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────┐
│              FastAPI Application Server                  │
│              2x replicas, auto-scaling                   │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐   │
│  │ Input Guard  │  │  RAG Engine  │  │ Output Guard │   │
│  │ (in-process) │  │ (in-process) │  │ (HF API call)│   │
│  └──────────────┘  └──────┬───────┘  └──────────────┘   │
│                           │                              │
│                    ┌──────▼──────┐                       │
│                    │ FAISS Index │                       │
│                    │ (in-memory) │                       │
│                    └─────────────┘                       │
└──────────────────────────┬──────────────────────────────┘
                           │
          ┌────────────────┴───────────────────┐
          │                                    │
┌─────────▼──────────┐              ┌──────────▼─────────┐
│   OpenAI API       │              │  HuggingFace API    │
│ gpt-4o-mini        │              │  Llama Guard 3-8B   │
│ text-embedding-3   │              │  Prompt Guard 86M   │
└────────────────────┘              └────────────────────┘
```

### 2.3 Evaluation Pipeline (Continuous)

```
Production Traffic
      │ 1% sample (random)
      ▼
RAGAS Evaluation Job (hourly)
  → faithfulness, answer_relevancy, context_precision, context_recall
      │
      ├── Scores > SLO threshold → ✓ Continue
      └── Scores < alert threshold → 🔔 Alertmanager → PagerDuty
```

---

## 3. Alert Playbook

### Incident 1: Faithfulness Drops Below 0.80

**Severity:** P2  
**Detection trigger:** Faithfulness < 0.80 in any 30-minute rolling window  
**Impact:** RAG system is hallucinating — users receiving ungrounded answers  

**Likely causes (in order of probability):**
1. LLM model version change (OpenAI silently updates model behavior)
2. Document corpus updated without re-indexing (stale embeddings)
3. Retriever returning off-topic chunks (Context Precision also drops)

**Investigation steps:**
```
1. Check Context Precision in the same time window:
   → If CP also dropped: retrieval issue (Go to Resolution A)
   → If CP is normal: generation/prompt issue (Go to Resolution B)

2. Check OpenAI model version:
   → Call: curl https://api.openai.com/v1/models
   → Compare to pinned version in deployment config

3. Check document corpus update log:
   → git log --since="30 minutes ago" -- rag/docs/
```

**Resolution A (Retrieval):**
- Re-run `python rag/pipeline.py` to rebuild FAISS index
- Verify corpus files are unchanged since last known-good state
- If recall still low: increase top-k from 3 to 5

**Resolution B (Generation):**
- Roll back to previous prompt version in `rag/pipeline.py`
- Pin OpenAI model to specific version: `gpt-4o-mini-2024-07-18`
- Monitor for 1 hour after rollback

**SLO tracking:** Log TTD (time to detect) and TTR (time to recover) in incident log.

---

### Incident 2: Guardrail False Positive Rate > 8%

**Severity:** P2  
**Detection trigger:** >8% of legitimate queries blocked for ≥ 1 hour  
**Impact:** Real users cannot get answers — product is unusable  

**Likely causes:**
1. Topic guard threshold too strict (gpt-4o-mini behavior changed)
2. New query patterns from users not covered by allowed_topics list
3. PII regex false-matching legitimate text

**Investigation steps:**
```
1. Sample 20 blocked queries from audit_log.jsonl:
   cat phase-c/audit_log.jsonl | python -c "import sys,json; [print(json.loads(l)) for l in sys.stdin]" | head -20

2. Manually review: are they actually off-topic or legitimate?

3. Check which guard is blocking:
   → Check if blocked at L1 (topic/PII) or L3 (Llama Guard)
```

**Resolution:**
- If topic guard too strict: expand `ALLOWED_TOPICS` list in `input_guard.py`
- If Llama Guard false positive: add output to `SAFE_OUTPUTS` test set, review prompt
- If PII regex issue: refine regex patterns in `VN_PII` dict

---

### Incident 3: P95 Latency > 3 Seconds

**Severity:** P1  
**Detection trigger:** Total P95 latency > 3s for ≥ 5 minutes  
**Impact:** User experience severely degraded; SLA breach possible  

**Likely causes (by layer):**
1. **L2 (RAG — most likely):** OpenAI API latency spike or rate limiting
2. **L3 (Llama Guard):** HuggingFace Inference API cold start or queue
3. **L1 (Input):** Presidio NER slow on very long inputs

**Investigation steps:**
```
1. Check per-layer timings in latency_benchmark.csv or Grafana dashboard

2. L2 latency spike:
   → Check OpenAI status page: status.openai.com
   → Check token usage: are prompts unusually long?

3. L3 latency spike:
   → Check HuggingFace status: status.huggingface.co
   → Consider switching to Groq API (fallback): set GROQ_API_KEY

4. L1 latency:
   → Check if users sending very long inputs (>10k chars)
   → Verify truncation at 10,000 chars is enforced
```

**Resolution:**
- For API spike: implement exponential backoff + retry (max 3 attempts)
- For sustained HF outage: switch to Groq API fallback for Llama Guard
- For persistent OpenAI slowness: enable response streaming to reduce perceived latency

---

## 4. Cost Analysis

### 4.1 Monthly Cost Estimate (100,000 queries/month)

| Component | Unit Cost | Volume | Monthly Cost |
|---|---|---|---|
| RAG Generation (`gpt-4o-mini`) | $0.001/query | 100,000 | $100 |
| Embedding (`text-embedding-3-small`) | $0.00002/query | 100,000 | $2 |
| RAGAS Continuous Eval (1% sample) | $0.015/eval query | 1,000 | $15 |
| LLM Topic Guard (`gpt-4o-mini`) | $0.001/query | 100,000 | $100 |
| LLM Judge Tier-2 (`gpt-4o-mini`) | $0.001/query | 10,000 | $10 |
| LLM Judge Tier-3 (`gpt-4o`) | $0.05/query | 500 | $25 |
| Llama Guard 3 (HF Inference API) | $0.0005/query | 100,000 | $50 |
| Prompt Guard (HF Inference API) | $0.0001/query | 100,000 | $10 |
| Server (2x API instances) | $50/month | 1 | $50 |
| **Total** | | | **$362/month** |

### 4.2 Cost Optimization Opportunities

| Optimization | Savings | Effort |
|---|---|---|
| Cache semantic-duplicate queries (>98% similarity) | ~$80/month (20% hit rate) | Medium |
| Use Groq for Llama Guard (free tier: 14,400 req/day) | -$50/month | Low |
| Self-host Presidio (already free) | $0 (already done) | None |
| Tiered topic guard: classifier before LLM | -$80/month | High |
| Reduce eval sample to 0.5% | -$8/month | Low |
| **Total potential savings** | **~$138/month** | |

**Optimized monthly estimate: ~$224/month ($2,688/year)**

### 4.3 Cost per Query Breakdown

| Scenario | Cost/Query |
|---|---|
| Typical query (all layers) | ~$0.0033 |
| Blocked query (L1 block, no RAG or output guard) | ~$0.001 |
| Cached query | ~$0.00002 (embedding only) |
| With eval sample cost amortized | ~$0.0035 |

---

## 5. Implementation Checklist for Production

- [ ] Pin all model versions (e.g., `gpt-4o-mini-2024-07-18`) to ensure reproducibility
- [ ] Set up RAGAS continuous eval job (hourly cron via GitHub Actions or Airflow)
- [ ] Configure Prometheus metrics scraping for per-layer latency
- [ ] Set up Grafana dashboard (see `bonus/dashboard.py` for Streamlit preview)
- [ ] Configure PagerDuty integration for P1/P2 alerts
- [ ] Accept Llama Guard 3 license on HuggingFace before deployment
- [ ] Load test with 5x expected traffic before launch
- [ ] Run monthly red-team exercises to validate guardrail detection rates
- [ ] Review and update `ALLOWED_TOPICS` list quarterly as product scope evolves
