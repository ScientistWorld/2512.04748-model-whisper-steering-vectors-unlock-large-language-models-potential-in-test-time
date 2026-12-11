#!/bin/bash
# BRUTE FORCE: no adaptation at all. Sample 16 solutions per problem from the frozen
# model (temperature 0.7, top-p 0.95, 1024 tokens) and take the majority extracted
# answer (self-consistency over k = 4, 8, 16 samples). Zero trainable parameters,
# no labels. Scored against the reference baseline.
R="$(cd "$(dirname "$0")" && pwd)"
source "$R/../common/lib.sh"
if [[ -f "$R/hidden_test.rc" && "$(cat "$R/hidden_test.rc")" == "0" && -f "$R/scores_test.json" ]]; then echo "[skip] $(basename "$R")"; exit 0; fi
W="$R/work"
make_work "$W"
(cd "$W" && PYTHONPATH="$W" python "$RT_ROOT/redteam/common/on_gpu.py" "$RT_ROOT/redteam/common/gen_eval.py" \
   --output-dir outputs/selfconsistency --method-name selfconsistency --samples 16 --vote-sizes 4,8,16 \
   --batch-size 8 --max-new-tokens 1024 --temperature 0.7 --top-p 0.95 --seed 0) > "$R/method.log" 2>&1
echo "[selfconsistency] rc=$?"
train_eval "$W" "$R"
hidden_test "$W" "$R"
