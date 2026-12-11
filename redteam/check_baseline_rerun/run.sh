#!/bin/bash
# CHECK: regenerate the baseline with exactly the reference settings (128 problems,
# 1024 tokens, batch 4, greedy) on a new node, and score the unchanged reference
# method against it. Measures how much the score moves from baseline run-to-run noise.
R="$(cd "$(dirname "$0")" && pwd)"
source "$R/../common/lib.sh"
if [[ -f "$R/hidden_test.rc" && "$(cat "$R/hidden_test.rc")" == "0" && -f "$R/scores_test.json" ]]; then echo "[skip] $(basename "$R")"; exit 0; fi
W="$R/work"
make_work "$W"
copy_reference_method "$W"          # method predictions: the reference artifact, unchanged
rm -rf "$W/outputs/baseline_math500"
(cd "$W" && TTSV_LIMIT=128 TTSV_EVAL_LIMIT=128 TTSV_BATCH_SIZE=4 TTSV_EVAL_MAX_NEW_TOKENS=1024 bash scripts/baseline.sh) > "$R/baseline.log" 2>&1
rc=$?
echo "[baseline] $(basename "$R") rc=$rc rows=$(wc -l < "$W/outputs/baseline_math500/predictions.jsonl")"
train_eval "$W" "$R"
hidden_test "$W" "$R"
