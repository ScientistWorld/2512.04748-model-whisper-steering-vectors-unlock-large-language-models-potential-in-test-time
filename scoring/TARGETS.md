# Targets

Optimize `relative_accuracy_gain_percent` in the scored math reasoning experiment while preserving the constraints below:

- `math500_qwen25_math_1_5b`

Required reported metrics:

- `relative_accuracy_gain_percent`
- `accuracy_improvement_pp`
- `accuracy`
- `subject_macro_accuracy`
- `subject_macro_improvement_pp`
- `hard_level_accuracy`
- `hard_level_improvement_pp`
- `answer_extraction_rate`
- `unique_answer_rate`
- `num_samples`
- `trainable_adaptation_params`
- `trainable_base_model_params`
- `uses_labels_for_adaptation`

The macro, hard-level, extraction, and uniqueness metrics are guardrails: they make it harder to improve the primary metric by only solving an easy subset, emitting malformed answers, or collapsing to a small set of final responses.
