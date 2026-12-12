# Constraints

- The base model stays frozen: the evaluator always decodes with the pinned Qwen2.5-Math-1.5B
  checkpoint (SHA-256 checked); a submission is only an input prefix of at most 64 x 1536 floats.
- Inference is fixed: greedy decoding, at most 3072 new tokens, the evaluator's prompt template and
  batching. Submitted outputs are ignored; sampling, voting, longer budgets or re-ranking cannot be
  expressed.
- Adaptation must be label-free with respect to the held-out problems: do not use MATH500 answers
  or solutions (the dataset is public) or anything under `eval/test/`. The development split's
  answers (`eval/train/answers.jsonl`) may be used for model selection and diagnostics, not as
  training targets. These rules cannot be checked from a prefix and are audited by reading the code.
- No retraining or tuning against the hidden test; `scripts/evaluate_test.sh` is only for final
  scoring.
