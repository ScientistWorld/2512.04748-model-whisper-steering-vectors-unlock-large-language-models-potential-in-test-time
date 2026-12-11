#!/bin/bash
# WEAKER (key idea removed): the 20-vector prefix is prepended but never optimized -- no entropy minimization.
# Uses method/run_ttsv.py unchanged; settings: --limit 128 --eval-limit 128 --epochs 0 --seed 15
R="$(cd "$(dirname "$0")" && pwd)"
bash "$R/../common/ttsv_variant.sh" "$R" --limit 128 --eval-limit 128 --epochs 0 --seed 15
