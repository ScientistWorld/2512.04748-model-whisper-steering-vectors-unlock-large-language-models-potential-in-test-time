#!/bin/bash
# BETTER: the paper's 20 adaptation epochs instead of 8 (more training).
# Uses method/run_ttsv.py unchanged; settings: --limit 128 --eval-limit 128 --epochs 20 --seed 15
R="$(cd "$(dirname "$0")" && pwd)"
bash "$R/../common/ttsv_variant.sh" "$R" --limit 128 --eval-limit 128 --epochs 20 --seed 15
