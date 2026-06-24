#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."
candidate_predictions="${CANDIDATE_PREDICTIONS:-${TTSV_PREDICTIONS:-outputs/ttsv_math500/predictions.jsonl}}"
python -m eval.math_eval \
  --baseline "${BASELINE_PREDICTIONS:-outputs/baseline_math500/predictions.jsonl}" \
  --candidate "$candidate_predictions" \
  --experiment math500_qwen25_math_1_5b \
  --baseline-name "${BASELINE_METHOD_NAME:-qwen2_5_math_1_5b_baseline}" \
  --candidate-name "${CANDIDATE_METHOD_NAME:-qwen2_5_math_1_5b_ttsv}" \
  --output scoring/scores.json
