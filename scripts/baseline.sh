#!/bin/bash
# Regenerate the evaluator-held comparison outputs (GPU, ~35 min): the frozen model without any
# prefix and the untrained 20-vector N(0,1) prefix stored in eval/<split>/random_prefix_control.pt,
# both greedy-decoded by the evaluator's own decoder, written next to the answer files.
set -euo pipefail

cd "$(dirname "$0")/.."
python eval/train/evaluate.py --write-fixed
python eval/test/evaluate.py --write-fixed
