#!/bin/bash
# Reference TTSV run at the paper's settings (GPU, ~45 min): L=20, N(0,1) init, 20 epochs over
# all 500 unlabeled MATH500 prompts, batch 16, AdamW 1e-3 -> 1e-5, 256 sampled training tokens.
# Writes outputs/qwen2_5_math_1_5b_ttsv/steering_prefix.pt; the evaluator performs the paper's
# inference step itself (greedy decoding, 3072 new tokens, prefix prepended).
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:${PYTHONPATH}}"
python -m method.run_ttsv --output-dir outputs/qwen2_5_math_1_5b_ttsv --seed "${TTSV_SEED:-0}" --skip-eval
