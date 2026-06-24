# Constraints

The base causal language model must remain frozen during adaptation. `trainable_base_model_params` must be zero for TTSV-style runs.

Gold answers may be used only by evaluation code after predictions are written. Adaptation must be label-free, so `uses_labels_for_adaptation` must be zero.

Runs should use the provided benchmark rows in `data/downloads/math_benchmarks/` and produce prediction JSONL artifacts consumable by `scripts/evaluate.sh`.
