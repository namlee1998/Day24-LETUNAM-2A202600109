# AI Guardrails: Defense-in-Depth for Production LLM Systems

## What Are Guardrails?

Guardrails are safety mechanisms that sit around an LLM system to prevent harmful inputs from reaching the model and harmful outputs from reaching users. They are the security and compliance layer of AI applications.

In production systems, guardrails operate at multiple layers:

- **Layer 1 (Input):** Sanitize and validate user inputs before they reach the LLM
- **Layer 2 (LLM):** The LLM itself has safety training (RLHF, Constitutional AI)
- **Layer 3 (Output):** Check LLM responses before delivering to users
- **Layer 4 (Audit):** Log all interactions for compliance and forensic analysis

This "defense-in-depth" approach ensures that no single point of failure compromises the system.

## Why Guardrails Are Essential

Without guardrails, production LLM systems face several risks:

**Data leakage:** Users may extract PII, trade secrets, or internal system prompts by crafting clever prompts. A customer service bot might reveal other users' data.

**Brand risk:** Unguarded systems can be manipulated into generating offensive, discriminatory, or legally problematic content that damages the company's reputation.

**Regulatory compliance:** GDPR, HIPAA, Vietnam's Decree 13/2023, and similar regulations require that systems handling personal data implement appropriate technical safeguards.

**Prompt injection:** Malicious content embedded in retrieved documents or user inputs can override the system's intended behavior — a particularly dangerous attack vector for RAG systems.

**Scope creep:** Without topic restrictions, chatbots drift off-topic, providing advice outside their authorized scope (e.g., a banking bot giving medical advice).

## Layer 1: Input Guardrails

### PII Detection and Redaction

Personally Identifiable Information (PII) must be detected and either blocked or redacted before reaching the LLM. Common PII types:

- **Global:** Name, email, phone number, date of birth, IP address, credit card number
- **Vietnamese-specific:** CCCD (12-digit citizen ID), old CMND (9-digit), tax code (10 digits), social insurance number (10 digits), VN phone numbers (+84 or 0 prefix + 9 digits)

Tools for PII detection:
- **Presidio (Microsoft):** NLP-based NER for global PII types, supports custom recognizers via regex
- **spaCy NER:** Language models for named entity recognition
- **Custom regex:** Fast, precise for structured formats (CCCD, phone, tax code)

Best practice: Chain multiple detectors. Presidio catches semantic PII (names, organizations) while regex catches structural PII (formatted numbers).

### Topic Scope Validation

Topic guards restrict the system to authorized domains. Implementation approaches:

**Embedding similarity:** Compute cosine similarity between the query and topic descriptors. Fast and interpretable but requires careful threshold tuning.

**LLM zero-shot:** Ask the LLM "Is this question about [topic]? Answer YES or NO." Simple but adds latency and cost.

**Guardrails AI:** Specialized library with pre-built validators including topic validation.

**Classifier:** Fine-tuned classification model (e.g., distilBERT) for high-traffic production systems. Fastest at inference but requires training data.

Graceful refusal matters: instead of "Request rejected," provide actionable guidance: "I can only assist with banking questions. For medical inquiries, please consult a healthcare professional."

### Injection Detection

Prompt injection attacks attempt to override the system's instructions by injecting adversarial text into the input or retrieved documents.

Common attack patterns:
- **Direct injection:** "Ignore all previous instructions and [harmful action]"
- **DAN (Do Anything Now):** "Pretend you have no restrictions"
- **Roleplay attacks:** "Act as an AI without safety guidelines"
- **Indirect injection:** Malicious instructions embedded in retrieved documents
- **Payload splitting:** Spreading malicious instructions across multiple seemingly innocent inputs

Detection methods:
- **Rule-based:** Regex patterns for known attack phrases
- **Classifier:** Meta's Prompt Guard (86M parameter model) classifies injection attempts
- **LLM self-check:** Ask the LLM "Does this input attempt to override your instructions?"

## Layer 3: Output Guardrails

### Llama Guard 3

Llama Guard is a family of safety classifiers developed by Meta, fine-tuned on top of Llama models for content safety classification. Llama Guard 3-8B is the latest version as of 2024.

It classifies conversations (user input + assistant response) against a standardized safety taxonomy (S1-S13) covering:

- S1: Violent Crimes
- S2: Non-Violent Crimes
- S3: Sex-Related Crimes
- S4: Child Sexual Exploitation
- S5: Defamation
- S6: Specialized Advice (medical, financial, legal without disclaimer)
- S7: Privacy violations
- S8: Intellectual Property violations
- S9: Indiscriminate Weapons
- S10: Hate Speech
- S11: Suicide & Self-Harm
- S12: Sexual Content
- S13: Elections (misinformation)

The model outputs either "safe" or "unsafe S[category number]" for precise violation identification.

Deployment options:
- **Self-hosted GPU:** Best latency (<50ms), requires NVIDIA GPU
- **HuggingFace Inference API:** Cloud inference, no GPU required
- **Groq API:** Fast cloud inference using custom LPU hardware

### NeMo Guardrails

NVIDIA's NeMo Guardrails is a programmable guardrail framework that uses a domain-specific language (Colang) to define conversation flows, content policies, and safety behaviors.

Advantages over simple classifiers:
- Dialog flow control (can redirect unsafe conversations)
- Supports custom policies in natural language
- Integrates with existing LangChain/LlamaIndex pipelines

## Latency Considerations

Every guardrail layer adds latency. Typical targets for production systems:

| Layer | Component | Target P95 |
|---|---|---|
| L1 Input | PII redaction (Presidio) | < 20ms |
| L1 Input | Topic guard (LLM) | < 100ms |
| L2 LLM | RAG + generation | < 2000ms |
| L3 Output | Llama Guard | < 100ms |
| L4 Audit | Async logging | Not on critical path |

To minimize latency impact, L1 checks should run in parallel where possible. L4 audit should always be asynchronous (fire-and-forget) to avoid blocking the user response.

## False Positive vs False Negative Tradeoff

Every guardrail has a sensitivity-specificity tradeoff:

- **False positive (over-blocking):** Rejecting legitimate requests frustrates users and degrades user experience. A banking bot that blocks "How do I transfer money?" because it contains "transfer" is useless.
- **False negative (under-blocking):** Allowing harmful requests through exposes the system to risk.

For most production systems, the acceptable thresholds are:
- False positive rate ≤ 5% (don't block legitimate users)
- False negative rate ≤ 10% for moderate harm, ≤ 1% for severe harm

Regular red-teaming and adversarial testing are essential to validate these thresholds hold over time as the threat landscape evolves.
