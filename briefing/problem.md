# Problem

Given an unlabeled set of mathematical reasoning prompts and a fixed pretrained causal language model, improve answer accuracy at test time without using gold answers and without changing the model's internal weights.

The benchmark task in this environment is MATH500-style problem solving. A system receives a problem statement and must generate a chain-of-thought style response whose final answer is recoverable from a `\boxed{...}` expression or final numeric answer.

Any future method must produce prediction artifacts in the same JSONL format consumed by `scripts/evaluate.sh`.
