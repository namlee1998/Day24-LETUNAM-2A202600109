# Production AI Systems: From Prototype to Scale

## The Gap Between Prototype and Production

A working demo in a Jupyter notebook and a production-ready system serving thousands of users are fundamentally different things. The demo answers "does this work?" Production answers "can this work reliably, safely, and economically at scale?"

Common prototype-to-production failures:
- Works in demo, fails on real user inputs (distribution shift)
- Slow enough for demo, too slow for real-time use
- Cheap for 10 test queries, expensive for 1 million production queries
- No monitoring: failures go undetected for days

## SLOs, SLAs, and Error Budgets

### Service Level Objectives (SLOs)

SLOs are measurable targets for service quality that the engineering team commits to maintaining. For RAG systems, relevant SLOs include:

**Latency SLOs:**
- P50 (median) end-to-end latency < 1.5 seconds
- P95 latency < 3 seconds (95% of requests respond within 3s)
- P99 latency < 8 seconds (extreme outliers)

**Quality SLOs:**
- Faithfulness ≥ 0.85 over any rolling 24-hour window
- Answer Relevancy ≥ 0.80
- Guardrail false positive rate ≤ 5%

**Availability SLOs:**
- System uptime ≥ 99.9% (about 8.7 hours downtime per year)
- Error rate (5xx responses) ≤ 0.1%

### SLA vs SLO

SLOs are internal targets. SLAs (Service Level Agreements) are contractual commitments to customers with financial penalties for violations. SLOs should be stricter than SLAs to provide buffer.

### Error Budgets

Error budget = 1 - SLO. If the uptime SLO is 99.9%, the error budget is 0.1% (~43 minutes/month).

Error budgets enable data-driven decisions: when the budget is exhausted, halt new feature deployments and focus on reliability. When budget is healthy, move fast.

## Monitoring Architecture

### What to Monitor

**Infrastructure metrics (standard):**
- CPU/memory/GPU utilization
- Network throughput and latency
- Disk I/O (for vector DB operations)

**Application metrics (custom):**
- Request volume and response times (per percentile)
- Error rates by type (retrieval errors, LLM errors, guardrail blocks)
- Cache hit rate (for embedding cache)

**AI/ML metrics (novel):**
- RAGAS scores (faithfulness, relevancy, precision, recall) — sampled
- Guardrail trigger rates (what fraction of requests are blocked/modified)
- LLM cost per request (token usage)
- Embedding distribution drift (is the query distribution shifting?)

### Observability Stack

A typical production observability stack for AI systems:

| Layer | Tool | Purpose |
|---|---|---|
| Metrics | Prometheus + Grafana | Numeric metrics, dashboards, alerting |
| Traces | Jaeger / OpenTelemetry | Request flow tracing across services |
| Logs | ELK Stack / Cloud Logging | Full request/response logging for audit |
| AI-specific | LangSmith / Langfuse | LLM call tracing, prompt version tracking |

LangSmith and Langfuse are particularly valuable for AI systems because they capture the full LLM interaction including prompts, retrieved documents, and responses — enabling debugging of specific failures.

## Cost Optimization

LLM API costs are the dominant operating expense for most AI systems. Optimization strategies:

### Caching

**Embedding cache:** Identical queries produce identical embeddings. Cache embeddings with the query string as key.

**Response cache:** For queries that recur frequently with identical intent, cache the full response. Use semantic deduplication (if query embedding similarity > 0.98, return cached response).

**KV cache:** For multi-turn conversations, the initial system prompt tokens can be cached across turns (OpenAI prompt caching, Anthropic prompt caching).

### Model Selection (Tiered Architecture)

Not all requests need the most capable (and expensive) model:

- **Tier 1 (classification, routing):** `gpt-4o-mini` or specialized classifiers — <$0.001/request
- **Tier 2 (standard queries):** `gpt-4o-mini` — ~$0.001/request
- **Tier 3 (complex queries, escalations):** `gpt-4o` — ~$0.05/request

A routing layer classifies each query and directs it to the appropriate tier, reducing cost by 10-50x compared to using GPT-4 for everything.

### Context Window Management

LLM cost scales with input+output tokens. Strategies to reduce token usage:
- Limit number of retrieved chunks (3-5 is usually sufficient)
- Compress retrieved context to remove boilerplate
- Summarize conversation history rather than including full transcript
- Use structured output formats (JSON) to reduce verbose responses

## Deployment Patterns

### Blue-Green Deployment

Maintain two identical environments (blue=current, green=new). Deploy new version to green, run eval tests, then switch traffic. Instant rollback by switching back.

For AI systems: ensure RAGAS scores are measured on green before switching traffic.

### Canary Deployment

Gradually shift traffic to new version: 1% → 5% → 25% → 100%. Monitor metrics at each step. Roll back if anomalies are detected.

Particularly valuable for AI systems where quality degradation may be subtle and only visible in aggregate metrics.

### Shadow Mode Testing

Run new model/pipeline on all production traffic without serving results to users. Compare shadow results to production results to identify quality differences before launch.

## Incident Management

When production quality degrades, a structured response process reduces time to resolution:

**Detection:** Automated alerts when metrics breach SLO thresholds. Target time to detect (TTD) < 5 minutes.

**Triage:** Classify incident severity (P1: outage, P2: quality degradation, P3: minor issue).

**Investigation:** Use distributed tracing and LLM-specific logs to identify whether failure is in retrieval, generation, guardrails, or infrastructure.

**Resolution:** Apply fix (rollback, configuration change, emergency prompt update).

**Post-mortem:** Document root cause, impact, and preventive measures within 48 hours.

The mean time to recovery (MTTR) is a key reliability metric. For P1 incidents, target MTTR < 30 minutes.
