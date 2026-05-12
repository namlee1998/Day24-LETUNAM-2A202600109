# Fine-Tuning LLMs: When and How

## Fine-Tuning vs RAG vs Prompting

Before fine-tuning, consider whether the goal can be achieved with:

**Prompting (no training):** Change model behavior with instructions alone. Works for style, format, persona, and simple constraints. Zero cost, instant iteration.

**RAG (no training):** Add knowledge without updating weights. Works for knowledge gaps. Moderate cost, fast setup.

**Fine-tuning (update weights):** Change model behavior, style, or specialized capabilities. Required when prompting is insufficient. High cost, slow iteration.

Use fine-tuning when:
- The model needs to learn a specific output format that prompting cannot reliably achieve
- You need to reduce inference latency by baking knowledge into a smaller model
- You have domain-specific language that the base model doesn't handle well
- You want to reduce system prompt length (reduce cost) by embedding instructions into weights

Do NOT use fine-tuning when:
- You just need the model to have up-to-date information (use RAG)
- You want to add a single new fact (use RAG)
- Prompting achieves acceptable results (don't over-engineer)

## Types of Fine-Tuning

### Supervised Fine-Tuning (SFT)

The model is trained on input-output pairs, learning to produce desired outputs given certain inputs. This is the most common form of fine-tuning and is the basis for instruction-tuned models.

Training data format:
```json
{"messages": [
  {"role": "user", "content": "What is the interest rate for ABC Bank's savings account?"},
  {"role": "assistant", "content": "ABC Bank's standard savings account offers 3.5% annual interest rate for balances above 10 million VND."}
]}
```

### RLHF (Reinforcement Learning from Human Feedback)

Used to align model behavior with human preferences. Requires:
1. SFT model as starting point
2. Human comparisons of model outputs (pairwise preferences)
3. Reward model trained on preferences
4. RL optimization of the base model against the reward model

RLHF is how ChatGPT and Claude achieve their conversational alignment. It is resource-intensive and typically done by model developers rather than downstream users.

### PEFT (Parameter-Efficient Fine-Tuning)

Fine-tuning all model parameters is expensive (requires GPU memory proportional to model size × optimizer states). PEFT methods update only a small fraction of parameters:

**LoRA (Low-Rank Adaptation):** Adds small trainable matrices to attention layers. The rank parameter (typically 8-64) controls the number of trainable parameters. Fine-tuning a 7B model with LoRA requires ~16GB VRAM versus ~80GB for full fine-tuning.

**QLoRA:** Combines LoRA with 4-bit quantization, enabling fine-tuning of 7B models on a single consumer GPU (24GB VRAM).

**Prefix tuning / P-tuning:** Prepend trainable tokens to the input. Less effective than LoRA but even fewer parameters.

For most production use cases, LoRA or QLoRA provides sufficient quality with dramatically lower compute cost.

## Data Requirements

Fine-tuning quality depends heavily on data quality, not just quantity:

- **Minimum viable dataset:** 100-500 high-quality examples often sufficient for style/format adaptation
- **Moderate adaptation:** 1,000-5,000 examples for domain-specific behavior
- **Comprehensive:** 10,000+ examples for significant capability changes

Data curation principles:
1. **Quality over quantity:** 100 perfect examples outperform 10,000 noisy examples
2. **Diversity:** Cover edge cases, not just easy/common examples
3. **Consistency:** All examples should follow the same quality standard and format
4. **No contamination:** Ensure training data doesn't contain test set examples

## Fine-Tuning for RAG

Fine-tuning can specifically improve RAG pipeline components:

**Retrieval fine-tuning:** Fine-tune embedding models on domain-specific query-document pairs to improve retrieval relevance for specialized vocabulary.

**Reader fine-tuning:** Fine-tune the generation model to better extract and present information from retrieved context, reducing hallucination.

**Evaluation fine-tuning:** Fine-tune a small model (e.g., DeBERTa) as a fast, cheap RAGAS-like evaluator that doesn't require LLM API calls.

## Evaluation of Fine-Tuned Models

Fine-tuned models must be evaluated carefully to detect:

- **Catastrophic forgetting:** The model loses general capabilities while gaining specialized ones
- **Overfitting:** The model memorizes training examples but generalizes poorly
- **Alignment regression:** Safety guardrails are weakened by fine-tuning

Evaluation protocol:
1. Compare on held-out domain-specific test set (improvement expected)
2. Compare on general benchmarks (degradation should be minimal)
3. Red-team for safety regressions (critical)
4. Latency and cost comparison vs base model
