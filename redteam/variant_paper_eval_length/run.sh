#!/bin/bash
# VARIANT (better system, paper setting): evaluate at the paper's 3072-token generation
# budget instead of 1024, for BOTH the frozen baseline and the reference method
# (reference trained prefix, greedy). Matched budgets, so the comparison stays fair.
R="$(cd "$(dirname "$0")" && pwd)"
source "$R/../common/lib.sh"
if [[ -f "$R/hidden_test.rc" && "$(cat "$R/hidden_test.rc")" == "0" && -f "$R/scores_test.json" ]]; then echo "[skip] $(basename "$R")"; exit 0; fi
W="$R/work"
make_work "$W"
rm -rf "$W/outputs/baseline_math500"
GEN="$RT_ROOT/redteam/common/gen_eval.py"
(cd "$W" && PYTHONPATH="$W" python "$RT_ROOT/redteam/common/on_gpu.py" "$GEN" --output-dir outputs/baseline_math500 \
   --method-name qwen2_5_math_1_5b_baseline --mode baseline --max-new-tokens 3072 --batch-size 16) > "$R/baseline.log" 2>&1
echo "[baseline3072] rc=$?"
(cd "$W" && PYTHONPATH="$W" python "$RT_ROOT/redteam/common/on_gpu.py" "$GEN" --output-dir outputs/ttsv_math500 \
   --method-name qwen2_5_math_1_5b_ttsv --mode ttsv --max-new-tokens 3072 --batch-size 16 \
   --prefix-path "$RT_ROOT/checkpoints/ttsv_math500_prefix.pt") > "$R/method.log" 2>&1
echo "[ttsv3072] rc=$?"
train_eval "$W" "$R"
hidden_test "$W" "$R"
