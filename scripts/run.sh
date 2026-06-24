#!/bin/bash
set -euo pipefail

cd /home/user
export TTSV_LIMIT="${TTSV_LIMIT:-128}"
export TTSV_EVAL_LIMIT="${TTSV_EVAL_LIMIT:-128}"
export TTSV_EPOCHS="${TTSV_EPOCHS:-8}"
export TTSV_BATCH_SIZE="${TTSV_BATCH_SIZE:-4}"
export TTSV_TRAIN_MAX_NEW_TOKENS="${TTSV_TRAIN_MAX_NEW_TOKENS:-256}"
export TTSV_EVAL_MAX_NEW_TOKENS="${TTSV_EVAL_MAX_NEW_TOKENS:-1024}"

scripts/baseline.sh
scripts/method.sh
scripts/evaluate.sh
python validate.py --compare
