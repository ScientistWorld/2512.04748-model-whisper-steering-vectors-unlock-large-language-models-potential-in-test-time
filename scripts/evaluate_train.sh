#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:${PYTHONPATH}}"

args=(
  --output-root "${OUTPUT_ROOT:-outputs}"
  --experiment "${EXPERIMENT_NAME:-math500_qwen25_math_1_5b}"
  --dataset "${EVAL_DATASET:-math500}"
  --output scoring/scores_train.json
)

if [[ -n "${BASELINE_PREDICTIONS:-}" ]]; then
  args+=(--baseline "${BASELINE_PREDICTIONS}")
fi

if [[ -n "${TTSV_PREDICTIONS:-}" ]]; then
  args+=(--prediction-file "${TTSV_PREDICTIONS}")
fi

python eval/train/evaluate.py "${args[@]}"
