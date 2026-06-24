#!/bin/bash
set -euo pipefail

cd /home/user
export TTSV_LIMIT="${TTSV_LIMIT:-64}"
export TTSV_EVAL_LIMIT="${TTSV_EVAL_LIMIT:-64}"
export TTSV_EPOCHS="${TTSV_EPOCHS:-5}"
export TTSV_BATCH_SIZE="${TTSV_BATCH_SIZE:-4}"
export TTSV_TRAIN_MAX_NEW_TOKENS="${TTSV_TRAIN_MAX_NEW_TOKENS:-128}"
export TTSV_EVAL_MAX_NEW_TOKENS="${TTSV_EVAL_MAX_NEW_TOKENS:-512}"

scripts/baseline.sh
scripts/method.sh
scripts/evaluate.sh
python validate.py --compare
