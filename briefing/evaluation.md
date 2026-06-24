# Evaluation

Evaluation reads method output artifacts, not method code. Each prediction JSONL row must include `idx`, `dataset`, and `prediction_text`; optional metadata includes response entropy and method name. The evaluator reloads reference answers from `data/` and ignores any method-supplied gold field.

The primary benefit metric is exact-answer accuracy after extracting the final boxed answer or final number from the model output. Constraint metrics check that test-time adaptation remains lightweight and label-free: trainable base-model parameters must remain zero, and gold labels must not be used during adaptation.

The main comparison is Qwen2.5-Math-1.5B on MATH500, matching the paper's Table 2. The reusable evaluator is `scripts/evaluate.sh`, which writes `scoring/scores.json`.
