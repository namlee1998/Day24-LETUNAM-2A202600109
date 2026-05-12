# Prompts Used (Academic Integrity Log)

## RAG Pipeline
- "Build a simple RAG pipeline using LangChain, FAISS, and OpenAI gpt-4o-mini. Load markdown docs from a directory, split into chunks of 500 tokens with 50 overlap, embed with OpenAIEmbeddings, store in FAISS, and expose a query function returning answer + source contexts."

## Phase A — RAGAS
- "Write a RAGAS testset generator script for 50 questions with 50% simple, 25% reasoning, 25% multi_context using gpt-4o-mini as both generator and critic LLM."
- "Write a RAGAS evaluation script that runs faithfulness, answer_relevancy, context_precision, context_recall on a CSV testset and saves results to CSV and JSON."
- "Write a failure cluster analysis script: find bottom 10 questions by average RAGAS score, group into clusters, output markdown report."

## Phase B — LLM Judge
- "Implement a pairwise LLM judge with swap-and-average for position bias mitigation. Use gpt-4o-mini. Output JSON with winner and reason."
- "Implement absolute scoring with 4 dimensions (accuracy, relevance, conciseness, helpfulness) on a 1-5 scale."
- "Compute Cohen's kappa between human labels and LLM judge results using sklearn."
- "Quantify position bias and length bias in LLM judge outputs."

## Phase C — Guardrails
- "Implement PII redaction using Presidio + custom Vietnamese regex patterns for CCCD, phone, tax code."
- "Implement topic scope validator using LLM zero-shot classification with gpt-4o-mini."
- "Build adversarial test set: DAN variants, roleplay, payload splitting, encoding attacks, indirect injection."
- "Implement output guardrail using Llama Guard 3-8B via HuggingFace Inference API (cloud, no local download)."
- "Build async full guardrail pipeline with L1 (input) parallel, L2 (RAG), L3 (output) parallel, L4 (audit async). Benchmark P50/P95/P99."

## Phase D — Blueprint
- "Write a production blueprint document for a RAG + guardrail system including SLO table, Mermaid architecture diagram, alert playbook with 3 incidents, and monthly cost analysis."

## Bonus
- "Implement cross-judge protocol using two different OpenAI models (gpt-4o-mini + gpt-4o) and aggregate by majority vote."
- "Implement Prompt Guard using meta-llama/Prompt-Guard-86M via HuggingFace Inference API."
- "Build a Streamlit eval dashboard showing RAGAS metrics, guardrail stats, and latency charts."
