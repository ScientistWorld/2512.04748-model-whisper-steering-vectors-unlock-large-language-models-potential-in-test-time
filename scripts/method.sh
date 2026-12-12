#!/bin/bash
# Reference TTSV run at the paper's settings (GPU, ~1.5 h): L=20, N(0,1) init, 20 epochs over
# all 500 unlabeled MATH500 prompts, batch 16, AdamW 1e-3 -> 1e-5, 256 sampled training tokens,
# then greedy decoding (3072 tokens). Writes outputs/qwen2_5_math_1_5b_ttsv/.
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:${PYTHONPATH}}"
python -m method.run_ttsv --output-dir outputs/qwen2_5_math_1_5b_ttsv --seed "${TTSV_SEED:-0}"
