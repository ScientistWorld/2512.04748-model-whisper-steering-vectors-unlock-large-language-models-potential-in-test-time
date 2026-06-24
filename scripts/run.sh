#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."

bash scripts/evaluate_train.sh "$PWD/checkpoints"
bash scripts/evaluate_test.sh "$PWD/checkpoints"
