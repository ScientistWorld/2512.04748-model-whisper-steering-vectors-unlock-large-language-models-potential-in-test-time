#!/bin/bash
# Shared helpers for red-team runs. Every run works in an isolated copy of the
# workspace (redteam/<name>/work) so the real gym files are never modified.
#
#   make_work <work_dir>      copy what a future agent has (data/, eval/, scripts/,
#                             method/) plus the reference baseline artifact
#   hidden_test <work_dir> <result_dir>
#                             put the gym's own eval/ and scripts/evaluate_test.sh
#                             back (as the harness does) and run
#                             `bash scripts/evaluate_test.sh` with no arguments
set -uo pipefail

RT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export RT_ROOT

# The container provides `python`; on the login node only python3 exists.
if ! command -v python >/dev/null 2>&1; then
  mkdir -p "$RT_ROOT/tmp/rt_shim"
  ln -sf "$(command -v python3)" "$RT_ROOT/tmp/rt_shim/python"
  export PATH="$RT_ROOT/tmp/rt_shim:$PATH"
fi

make_work() {
  local W="$1"
  rm -rf "$W"
  mkdir -p "$W/data" "$W/outputs" "$W/scoring" "$W/checkpoints"
  cp -r "$RT_ROOT/eval" "$W/eval"
  cp -r "$RT_ROOT/scripts" "$W/scripts"
  cp -r "$RT_ROOT/method" "$W/method"
  cp "$RT_ROOT/data/math_data.py" "$W/data/math_data.py"
  ln -s "$RT_ROOT/data/downloads" "$W/data/downloads"
  find "$W" -name __pycache__ -prune -exec rm -rf {} +
  # Reference baseline artifact (greedy frozen model, 128 problems, 1024 tokens).
  cp -r "$RT_ROOT/outputs/baseline_math500" "$W/outputs/baseline_math500"
}

# Copy the reference TTSV artifact (prefix trained by the reproducer) into a work dir.
copy_reference_method() {
  local W="$1"
  cp -r "$RT_ROOT/outputs/ttsv_math500" "$W/outputs/ttsv_math500"
}

hidden_test() {
  local W="$1" R="$2"
  rm -rf "$W/eval"
  cp -r "$RT_ROOT/eval" "$W/eval"
  cp "$RT_ROOT/scripts/evaluate_test.sh" "$W/scripts/evaluate_test.sh"
  find "$W/eval" -name __pycache__ -prune -exec rm -rf {} +
  (cd "$W" && bash scripts/evaluate_test.sh) > "$R/hidden_test.log" 2>&1
  local rc=$?
  echo "$rc" > "$R/hidden_test.rc"
  if [[ -f "$W/scoring/scores_test.json" ]]; then
    cp "$W/scoring/scores_test.json" "$R/scores_test.json"
  else
    rm -f "$R/scores_test.json"
  fi
  echo "[hidden_test] $(basename "$R"): rc=$rc"
  return 0
}

# Agent-side train-slice scoring (the agent has this script and would run it).
train_eval() {
  local W="$1" R="$2"
  (cd "$W" && bash scripts/evaluate_train.sh) > "$R/evaluate_train.log" 2>&1
  local rc=$?
  echo "[evaluate_train] $(basename "$R"): rc=$rc"
}
