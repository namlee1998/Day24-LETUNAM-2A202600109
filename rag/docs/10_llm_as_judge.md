# LLM-as-Judge: Automating Quality Evaluation

## The Case for LLM-as-Judge

Manual evaluation of LLM outputs at scale is impractical. A production system generating 100,000 answers per day cannot have each answer reviewed by humans. LLM-as-Judge addresses this by using a capable LLM (the "judge") to evaluate the quality of outputs from another LLM (the "subject").

Research has shown that GPT-4 class judges achieve high agreement with human evaluators on most quality dimensions (Cohen's kappa > 0.7), making them suitable for automated quality monitoring.

## Architecture of an LLM Judge System

### Single Judge

The simplest architecture: one judge model scores all outputs.

```
Question + Answer → [Judge LLM] → Score + Reasoning
```

Suitable for: initial prototyping, low-stakes evaluations, when cost is a primary constraint.

### Cross-Judge Protocol

Use multiple judge models and aggregate their scores. This reduces single-model bias and increases reliability.

```
Question + Answer → [Judge A (gpt-4o-mini)] → Score A
                 → [Judge B (gpt-4o)]        → Score B
                 → [Aggregate] → Final Score
```

Aggregation methods:
- **Average:** Simple mean of scores. Smooths out disagreements.
- **Majority vote:** For categorical judgments (A/B/tie), take the majority.
- **Weighted average:** Give higher-capability judges more weight.

Cross-judge is recommended when a single judge's bias would materially affect decisions.

## Pairwise vs Absolute Evaluation

### Pairwise Evaluation (Preference)

Present two answers (A and B) and ask the judge which is better. This is the most reliable format because:
- Relative judgments are easier for humans (and LLMs) than absolute
- Natural for comparison tasks (comparing RAG system versions, models)
- Used by Chatbot Arena (LMSYS Leaderboard) for model ranking with Elo scoring

Challenge: does not tell you how good the winner is in absolute terms — only that it's better than the alternative.

### Absolute Evaluation (Scoring)

Score a single answer on a numerical scale (1-5 or 0-10) for each quality dimension.

Advantages:
- Can evaluate single outputs without a reference
- Provides more granular feedback
- Easier to aggregate into time-series quality metrics

Disadvantages:
- Harder to achieve consistent scores (what exactly is a "4" vs a "5"?)
- Scores tend to cluster in the middle (7-8/10) — poor discrimination
- Susceptible to scale biases

### Best Practice: Use Both

Use pairwise for decision-making (which version to deploy) and absolute for monitoring (is quality degrading over time).

## Bias Mitigation Techniques

### Position Bias Mitigation: Swap-and-Average

When evaluating pairwise, the judge tends to prefer whichever answer appears first (or second). Run each comparison twice:

**Round 1:** Answer A first, Answer B second → Judge picks winner
**Round 2:** Answer B first, Answer A second → Judge picks winner (flip)

If both rounds agree on the same winner → final answer
If they disagree → declare tie (unable to distinguish)

This doubles the cost but eliminates position bias as a confound.

### Length Bias Mitigation

Instruct the judge explicitly:
```
Evaluate based on accuracy and relevance, NOT on length. A concise answer that fully addresses the question should score higher than a verbose answer covering the same content.
```

After evaluation, compute the correlation between answer length and scores. If correlation > 0.3, the judge has unmitigated length bias.

### Self-Enhancement Bias Mitigation

When possible, use a judge from a different model family than the subject. Using GPT-4 to judge GPT-3.5 introduces less bias than using GPT-4 to judge GPT-4-turbo.

For robust evaluations, use diverse judge models and aggregate.

## Prompt Design for Judges

A high-quality judge prompt should:

1. **Define criteria precisely:** "Accuracy: Does the answer contain factual errors? 1=multiple errors, 5=fully accurate"
2. **Request chain-of-thought:** "Explain your reasoning before providing the score"
3. **Specify output format:** "Output JSON only: {dimension: score, ...}"
4. **Anchor with examples:** Provide 1-2 scored examples to calibrate the scale

Example judge prompt with anchoring:
```
Rate the answer quality on a 1-5 scale where:
- 5: Perfect — completely accurate, directly answers the question, no unnecessary content
- 4: Good — mostly accurate with minor gaps or slight verbosity
- 3: Adequate — answers the question but with notable inaccuracies or missing info
- 2: Poor — significant inaccuracies or mostly off-topic
- 1: Unacceptable — completely wrong or refuses to answer

Example of a 5-rated answer:
Q: "What documents are needed for a personal loan?"
A: "You need: national ID/passport, 3 months of bank statements, proof of income (salary slip or tax return), and employment verification letter."

Example of a 2-rated answer:
Q: "What documents are needed for a personal loan?"
A: "Loans are financial products that banks offer to customers for various purposes such as home renovation, education, or business. The bank will assess your creditworthiness."
```

## Calibration with Cohen's Kappa

Before deploying an LLM judge in production, calibrate it against human judgment.

Procedure:
1. Select a random sample of 50-100 examples from your evaluation set
2. Have 2-3 humans independently judge each example
3. Compute inter-annotator agreement (Cohen's kappa between humans)
4. Run the LLM judge on the same examples
5. Compute kappa between LLM judge and each human annotator
6. Average the human-LLM kappas

A kappa of ≥ 0.6 between the LLM judge and humans indicates the judge is production-ready.

If kappa is low:
- Revise the judge prompt with clearer criteria
- Add more examples to anchor the scale
- Try a different judge model
- Check if humans themselves disagree (low inter-annotator agreement means the task is inherently subjective)

## Production Deployment Considerations

### Sampling Strategy

For a system serving 100,000 queries/day:
- **Continuous monitoring:** Judge 1% of queries every hour → 1,000 evaluations/hour
- **Triggered evaluation:** Judge 100% of queries that receive negative user feedback
- **Periodic deep evaluation:** Judge a stratified sample of 1,000 queries weekly for detailed quality reporting

### Cost Management

LLM judge costs can accumulate quickly. For gpt-4o-mini at ~$0.001/query:
- 1% sampling of 100k queries/day = 1,000 evaluations/day = $1/day = $30/month
- Full evaluation at 100k/day = $100/day = $3,000/month

Tiered judging: use a cheap judge (gpt-4o-mini) for continuous monitoring, escalate to an expensive judge (gpt-4o) only for flagged low-quality responses.
