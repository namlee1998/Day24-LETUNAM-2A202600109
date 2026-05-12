# Blog Post Draft: Lessons from Building a RAG Evaluation & Guardrail System

## Title: Building a Safer RAG System with LLM Evaluation and Guardrails

### Introduction
This project demonstrates a production-ready approach to evaluating and protecting a Retrieval-Augmented Generation (RAG) system. Instead of trusting a single model output, we combine automated metrics, LLM-as-judge evaluations, multiple guardrail layers, and monitoring to build a robust pipeline.

### What I built
- A RAG pipeline using FAISS and OpenAI embeddings
- RAGAS evaluation for faithfulness, relevance, and retrieval quality
- LLM-as-Judge pairwise and absolute scoring to surface model bias
- A defense-in-depth guardrail stack with PII detection, topic validation, and output safety
- Bonus items: cross-judge, prompt injection detection, live Streamlit dashboard, self-check hallucination detection, and semantic entropy uncertainty scoring

### Key learnings
- RAG systems are only as good as their retrieval. High context precision is easy, but context recall is often the failure mode.
- LLM judgment is powerful, but judge models have their own biases. Cross-judge and swap-and-average help reduce position and model preference bias.
- Guardrails must be layered. A single safety check is not enough for adversarial inputs.
- Monitoring latency and audit logs is critical for production readiness.

### Why this matters
Production AI systems need to balance usability, accuracy, and safety. By measuring both quality and risk, this pipeline makes it possible to deploy RAG solutions with confidence.

### Next steps
- Add Vietnamese-specific PII detection and topic classification
- Replace cloud-only guardrail checks with local NeMo or Llama Guard deployment
- Use semantic entropy and self-check signals for online query triage
- Build a public dashboard for live drift and safety monitoring

### Conclusion
This lab reinforced that evaluation and guardrails are not optional add-ons. They are essential components when moving from research prototypes to production AI.
