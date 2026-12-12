#!/bin/bash
# Score every method directory under outputs/ on the 300 held-out test problems.
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:${PYTHONPATH}}"
python eval/test/evaluate.py --outputs-dir outputs --output scoring/scores_test.json "$@"
