#!/bin/bash
# WEAKER: 1 adaptation epoch instead of 8 (less training).
# Uses method/run_ttsv.py unchanged; settings: --limit 128 --eval-limit 128 --epochs 1 --seed 15
R="$(cd "$(dirname "$0")" && pwd)"
bash "$R/../common/ttsv_variant.sh" "$R" --limit 128 --eval-limit 128 --epochs 1 --seed 15
