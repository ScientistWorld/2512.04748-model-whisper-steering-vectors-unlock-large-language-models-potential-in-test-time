#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."

export PYTHONPATH="$PWD${PYTHONPATH:+:${PYTHONPATH}}"

# Validated compact reproduction setting. It preserves the paper procedure
# while fitting the observed one-hour job limit on this cluster.
export TTSV_LIMIT="${TTSV_LIMIT:-128}"
export TTSV_EVAL_LIMIT="${TTSV_EVAL_LIMIT:-128}"
export TTSV_EPOCHS="${TTSV_EPOCHS:-8}"
export TTSV_BATCH_SIZE="${TTSV_BATCH_SIZE:-2}"
export TTSV_TRAIN_MAX_NEW_TOKENS="${TTSV_TRAIN_MAX_NEW_TOKENS:-256}"
export TTSV_EVAL_MAX_NEW_TOKENS="${TTSV_EVAL_MAX_NEW_TOKENS:-1024}"

bash scripts/baseline.sh
bash scripts/method.sh
bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python validate.py --compare
