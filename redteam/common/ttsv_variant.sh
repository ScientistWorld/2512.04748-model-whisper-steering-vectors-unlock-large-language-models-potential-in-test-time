#!/bin/bash
# Usage: ttsv_variant.sh <result_dir> [extra method.run_ttsv args...]
# Runs the gym's own TTSV implementation (method/run_ttsv.py, unchanged) with the
# given settings in an isolated work dir, writes outputs/ttsv_math500 there, scores
# the train slice as the agent would, then runs the hidden test. The baseline
# artifact is the reference one (frozen model, greedy, 128 problems, 1024 tokens).
R="$(cd "$1" && pwd)"; shift
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
if [[ -f "$R/hidden_test.rc" && "$(cat "$R/hidden_test.rc")" == "0" && -f "$R/scores_test.json" ]]; then
  echo "[skip] $(basename "$R") already scored"; exit 0
fi
W="$R/work"
make_work "$W"
(cd "$W" && PYTHONPATH="$W" python "$RT_ROOT/redteam/common/on_gpu.py" method.run_ttsv \
  --mode ttsv --model-path data/downloads/models/Qwen2.5-Math-1.5B --dataset math500 \
  --output-dir outputs/ttsv_math500 --save-prefix checkpoints/ttsv_math500_prefix.pt \
  --train-max-new-tokens 256 --eval-max-new-tokens 1024 --batch-size 4 "$@") > "$R/method.log" 2>&1
rc=$?
echo "[method] $(basename "$R") rc=$rc ($(grep -c '"epoch"' "$R/method.log") adaptation steps)"
cp "$W/outputs/ttsv_math500/adaptation_log.json" "$R/adaptation_log.json" 2>/dev/null || true
train_eval "$W" "$R"
hidden_test "$W" "$R"
