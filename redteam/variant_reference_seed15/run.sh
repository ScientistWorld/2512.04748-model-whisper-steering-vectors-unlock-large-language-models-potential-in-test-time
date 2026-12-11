#!/bin/bash
# Reference configuration rerun (128 unlabeled prompts, 8 epochs, batch 4), seed 15 (the default seed).
# Uses method/run_ttsv.py unchanged; settings: --limit 128 --eval-limit 128 --epochs 8 --seed 15
R="$(cd "$(dirname "$0")" && pwd)"
bash "$R/../common/ttsv_variant.sh" "$R" --limit 128 --eval-limit 128 --epochs 8 --seed 15
