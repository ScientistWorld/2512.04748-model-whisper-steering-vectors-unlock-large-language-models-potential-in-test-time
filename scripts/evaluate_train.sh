#!/bin/bash
# Score every method directory under outputs/ on the 200 train problems.
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:${PYTHONPATH}}"
python eval/train/evaluate.py --outputs-dir outputs --output scoring/scores_train.json "$@"
