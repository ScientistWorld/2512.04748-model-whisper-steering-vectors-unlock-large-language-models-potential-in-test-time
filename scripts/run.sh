#!/bin/bash
set -euo pipefail

cd /home/user
export TTSV_LIMIT="${TTSV_LIMIT:-160}"
export TTSV_EVAL_LIMIT="${TTSV_EVAL_LIMIT:-160}"
export TTSV_EPOCHS="${TTSV_EPOCHS:-8}"
export TTSV_BATCH_SIZE="${TTSV_BATCH_SIZE:-4}"
export TTSV_TRAIN_MAX_NEW_TOKENS="${TTSV_TRAIN_MAX_NEW_TOKENS:-256}"
export TTSV_EVAL_MAX_NEW_TOKENS="${TTSV_EVAL_MAX_NEW_TOKENS:-1024}"
export TTSV_AMC23_LIMIT="${TTSV_AMC23_LIMIT:-40}"
export FORCE_BASELINE="${FORCE_BASELINE:-1}"
export FORCE_TTSV="${FORCE_TTSV:-1}"
export FORCE_AMC23="${FORCE_AMC23:-0}"

if [[ "${FORCE_BASELINE}" == "1" || ! -f outputs/baseline_math500/predictions.jsonl ]]; then
  scripts/baseline.sh
fi

if [[ "${FORCE_TTSV}" == "1" || ! -f outputs/ttsv_math500/predictions.jsonl ]]; then
  scripts/method.sh
fi

if [[ "${FORCE_AMC23}" == "1" || "${INCLUDE_AMC23_SCORES:-0}" == "1" ]]; then
  if [[ ! -f outputs/baseline_amc23_transfer/predictions.jsonl ]]; then
    python -m method.run_ttsv \
      --mode baseline \
      --model-path data/downloads/models/Qwen2.5-Math-1.5B \
      --dataset amc23 \
      --limit "${TTSV_AMC23_LIMIT}" \
      --eval-limit "${TTSV_AMC23_LIMIT}" \
      --output-dir outputs/baseline_amc23_transfer \
      --batch-size "${TTSV_BATCH_SIZE}" \
      --eval-max-new-tokens "${TTSV_EVAL_MAX_NEW_TOKENS}"
  fi

  if [[ ! -f outputs/ttsv_amc23_transfer/predictions.jsonl ]]; then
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
  fi

  if [[ "${FORCE_AMC23}" == "1" || ! -f outputs/ttsv_amc23/predictions.jsonl ]]; then
    python -m method.run_ttsv \
      --mode ttsv \
      --model-path data/downloads/models/Qwen2.5-Math-1.5B \
      --dataset amc23 \
      --limit "${TTSV_AMC23_LIMIT}" \
      --eval-limit "${TTSV_AMC23_LIMIT}" \
      --output-dir outputs/ttsv_amc23 \
      --save-prefix checkpoints/ttsv_amc23_prefix.pt \
      --epochs "${TTSV_EPOCHS}" \
      --batch-size "${TTSV_BATCH_SIZE}" \
      --train-max-new-tokens "${TTSV_TRAIN_MAX_NEW_TOKENS}" \
      --eval-max-new-tokens "${TTSV_EVAL_MAX_NEW_TOKENS}"
  fi
fi

scripts/evaluate.sh
python validate.py --compare
