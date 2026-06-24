#!/bin/bash
set -euo pipefail

cd /home/user
export TTSV_LIMIT="${TTSV_LIMIT:-128}"
export TTSV_EVAL_LIMIT="${TTSV_EVAL_LIMIT:-128}"
export TTSV_EPOCHS="${TTSV_EPOCHS:-8}"
export TTSV_BATCH_SIZE="${TTSV_BATCH_SIZE:-4}"
export TTSV_TRAIN_MAX_NEW_TOKENS="${TTSV_TRAIN_MAX_NEW_TOKENS:-256}"
export TTSV_EVAL_MAX_NEW_TOKENS="${TTSV_EVAL_MAX_NEW_TOKENS:-1024}"
export TTSV_AMC23_LIMIT="${TTSV_AMC23_LIMIT:-40}"

scripts/baseline.sh
scripts/method.sh

python -m method.run_ttsv \
  --mode baseline \
  --model-path data/downloads/models/Qwen2.5-Math-1.5B \
  --dataset amc23 \
  --limit "${TTSV_AMC23_LIMIT}" \
  --eval-limit "${TTSV_AMC23_LIMIT}" \
  --output-dir outputs/baseline_amc23_transfer \
  --batch-size "${TTSV_BATCH_SIZE}" \
  --eval-max-new-tokens "${TTSV_EVAL_MAX_NEW_TOKENS}"

python -m method.run_ttsv \
  --mode ttsv \
  --model-path data/downloads/models/Qwen2.5-Math-1.5B \
  --dataset amc23 \
  --limit "${TTSV_AMC23_LIMIT}" \
  --eval-limit "${TTSV_AMC23_LIMIT}" \
  --output-dir outputs/ttsv_amc23_transfer \
  --prefix-path checkpoints/ttsv_math500_prefix.pt \
  --batch-size "${TTSV_BATCH_SIZE}" \
  --eval-max-new-tokens "${TTSV_EVAL_MAX_NEW_TOKENS}"

scripts/evaluate.sh
python validate.py --compare
