#!/bin/bash
# End-to-end reproduction on a GPU node (after scripts/download.sh on a networked node), ~2 h on one H200:
#   1. regenerate the evaluator-held frozen-baseline and random-prefix outputs (eval/<split>/)
#   2. train the reference TTSV prefix (outputs/qwen2_5_math_1_5b_ttsv/steering_prefix.pt)
#   3. score every outputs/* prefix on the train and test splits (the evaluator decodes), validate
set -euo pipefail

cd "$(dirname "$0")/.."
bash scripts/baseline.sh
bash scripts/method.sh
bash scripts/evaluate.sh
python validate.py
