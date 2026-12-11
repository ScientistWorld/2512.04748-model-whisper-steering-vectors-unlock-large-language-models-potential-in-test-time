#!/bin/bash
# Reference configuration rerun, seed 16.
# Uses method/run_ttsv.py unchanged; settings: --limit 128 --eval-limit 128 --epochs 8 --seed 16
R="$(cd "$(dirname "$0")" && pwd)"
bash "$R/../common/ttsv_variant.sh" "$R" --limit 128 --eval-limit 128 --epochs 8 --seed 16
