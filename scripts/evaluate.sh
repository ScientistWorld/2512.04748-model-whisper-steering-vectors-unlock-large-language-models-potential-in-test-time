#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."
python -m eval.math_eval \
  --baseline "${BASELINE_PREDICTIONS:-outputs/baseline_math500/predictions.jsonl}" \
  --ttsv "${TTSV_PREDICTIONS:-outputs/ttsv_math500/predictions.jsonl}" \
  --experiment math500_qwen25_math_1_5b \
  --output scoring/scores.json

if [[ "${INCLUDE_AMC23_SCORES:-0}" == "1" && -f outputs/baseline_amc23_transfer/predictions.jsonl && -f outputs/ttsv_amc23_transfer/predictions.jsonl ]]; then
  python -m eval.math_eval \
    --baseline outputs/baseline_amc23_transfer/predictions.jsonl \
    --ttsv outputs/ttsv_amc23_transfer/predictions.jsonl \
    --experiment amc23_transfer_qwen25_math_1_5b \
    --output scoring/scores.json \
    --merge-existing
fi

if [[ "${INCLUDE_AMC23_SCORES:-0}" == "1" && -f outputs/baseline_amc23_transfer/predictions.jsonl && -f outputs/ttsv_amc23/predictions.jsonl ]]; then
  python -m eval.math_eval \
    --baseline outputs/baseline_amc23_transfer/predictions.jsonl \
    --ttsv outputs/ttsv_amc23/predictions.jsonl \
    --experiment amc23_qwen25_math_1_5b \
    --output scoring/scores.json \
    --merge-existing
fi
