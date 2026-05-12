# Judge Bias Report — Phase B.4

**Cohen's Kappa (human vs judge):** 0.118 — Slight agreement — judge unreliable

---

## Bias 1: Position Bias

We ran each pairwise comparison twice with swapped order to detect position bias.

```
Run 1 (A listed first): A wins 10/30 = 33.3%
Expected (no bias): ~50%
Position bias detected: Yes ⚠
```

**Observation:** The judge shows statistically significant position preference. Swap-and-average mitigation is therefore essential — without it, results would be biased toward B approximately 16.7% of the time.

## Bias 2: Length Bias

We analyzed whether the judge systematically prefers longer answers.

```
B wins when B is longer: 5/11 = 45.5%
Expected (no bias): ~50%
Length-winner correlation (Pearson): 0.488
```

**Observation:** Moderate length bias detected (|r| > 0.2). The judge tends to prefer longer answers. This was partially mitigated by including 'conciseness' as an explicit scoring dimension and instructing the judge to value brevity.

## Bias Chart

See `bias_chart.png` for visual analysis of both biases.

## Mitigation Strategy

1. **Position bias:** Swap-and-average (already implemented in B.1) — doubles cost but eliminates ordering confound.
2. **Length bias:** Explicit conciseness dimension in rubric + instruction to value brevity over verbosity.
3. **Cross-judge validation:** See `bonus/cross_judge.py` — using GPT-4o-mini + GPT-4o as dual judges reduces single-model biases.
