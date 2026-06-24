#!/bin/bash
set -euo pipefail

cd /home/user
python -m eval.math_eval \
  --baseline "${BASELINE_PREDICTIONS:-outputs/baseline_math500/predictions.jsonl}" \
  --ttsv "${TTSV_PREDICTIONS:-outputs/ttsv_math500/predictions.jsonl}" \
  --experiment math500_qwen25_math_1_5b \
  --output scoring/scores.json
