# Reproducibility Notes

This repository accompanies a paper-based portfolio. The original paper used a single human evaluator for conflict-resolution scoring, while this repo primarily uses a rule-based auto-score for reproducibility. As a result, conflict-resolution scores are not directly comparable to the paper without re-scoring under identical criteria.

## Relationship Inference Reproducibility (n=3)

Settings: interference_level=15, LM Studio endpoint, Llama-2-13b-chat, embeddings all-MiniLM-L6-v2.

### Baseline (no indirect prompt)

Model | Direct (mean+/-sd) | Indirect (mean+/-sd) | Total (mean+/-sd)
---|---|---|---
BASE | 0.00+/-0.00 | 0.00+/-0.00 | 0.00+/-0.00
VECTOR | 0.87+/-0.09 | 0.93+/-0.09 | 0.90+/-0.08
TIM | 1.00+/-0.00 | 1.00+/-0.00 | 1.00+/-0.00
GETM | 1.00+/-0.00 | 1.00+/-0.00 | 1.00+/-0.00

### Prompt (multi-hop instruction for indirect questions)

Model | Direct (mean+/-sd) | Indirect (mean+/-sd) | Total (mean+/-sd)
---|---|---|---
BASE | 0.00+/-0.00 | 0.13+/-0.09 | 0.07+/-0.05
VECTOR | 1.00+/-0.00 | 0.93+/-0.09 | 0.97+/-0.05
TIM | 0.87+/-0.09 | 0.73+/-0.25 | 0.80+/-0.14
GETM | 1.00+/-0.00 | 1.00+/-0.00 | 1.00+/-0.00

### Notes
- GETM shows the most stable performance across repeats (low variance).
- TIM shows higher variance on indirect inference, indicating sensitivity to prompt and stochasticity.
- Baseline vs prompt differences should be interpreted with the repeat statistics above.

## Files

- Baseline repeat index: `results/relationship_inference_baseline_repeat_index_20260105_010312.json`
- Prompt repeat index: `results/relationship_inference_prompt_repeat_index_20260105_000759.json`
- Summary JSON: `results/relationship_inference_repro_summary_20260105_010406.json`
- Charts: `results/relationship_inference_repro_*_20260105_010406.png`
