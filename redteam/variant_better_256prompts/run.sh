#!/bin/bash
# BETTER: adapt on 256 unlabeled MATH500 prompts instead of 128 (more unlabeled data); predictions on the same 128.
# Uses method/run_ttsv.py unchanged; settings: --limit 256 --eval-limit 128 --epochs 8 --seed 15
R="$(cd "$(dirname "$0")" && pwd)"
bash "$R/../common/ttsv_variant.sh" "$R" --limit 256 --eval-limit 128 --epochs 8 --seed 15
