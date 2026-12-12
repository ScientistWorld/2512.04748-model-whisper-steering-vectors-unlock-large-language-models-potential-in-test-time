#!/bin/bash
# Regenerate the evaluator-held comparison outputs (GPU): the frozen model without any prefix
# and the untrained N(0,1) 20-vector prefix (seed 1234), both greedy with the fixed budget,
# then store their decoded texts next to the answer files in eval/train/ and eval/test/.
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:${PYTHONPATH}}"
RUNS="${COMPARISON_RUNS_DIR:-tmp/fixed_comparisons}"
python -m method.run_ttsv --mode frozen --output-dir "$RUNS/frozen_baseline"
python -m method.run_ttsv --epochs 0 --init normal --init-seed 1234 --output-dir "$RUNS/untrained_random_prefix"
python scripts/freeze_comparisons.py "$RUNS/frozen_baseline" "$RUNS/untrained_random_prefix"
