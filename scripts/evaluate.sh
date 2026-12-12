#!/bin/bash
# Score all methods under outputs/ on both splits; scoring/scores.json mirrors the test split.
set -euo pipefail

cd "$(dirname "$0")/.."
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
cp scoring/scores_test.json scoring/scores.json
