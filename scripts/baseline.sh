#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."
python -m method.run_ttsv \
  --mode baseline \
  --model-path data/downloads/models/Qwen2.5-Math-1.5B \
  --dataset math500 \
  --limit "${TTSV_LIMIT:-32}" \
  --eval-limit "${TTSV_EVAL_LIMIT:-32}" \
  --output-dir outputs/baseline_math500 \
  --batch-size "${TTSV_BATCH_SIZE:-2}" \
  --eval-max-new-tokens "${TTSV_EVAL_MAX_NEW_TOKENS:-256}"
