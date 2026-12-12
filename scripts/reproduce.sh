#!/bin/bash
# End-to-end reproduction on a GPU node (after scripts/download.sh on a networked node).
set -euo pipefail

cd "$(dirname "$0")/.."
bash scripts/baseline.sh
bash scripts/method.sh
bash scripts/evaluate.sh
python validate.py
