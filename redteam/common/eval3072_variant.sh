#!/bin/bash
# Usage: eval3072_variant.sh <result_dir> <source_variant_dir>
# Re-decodes the prefix trained by <source_variant_dir> (redteam/variant_*) at the
# paper's 3072-token budget and scores it against the frozen baseline also decoded
# at 3072 tokens (matched budgets). Tests whether the paper-length setting separates
# better from weaker methods where the 1024-token gym setting does not.
R="$(cd "$1" && pwd)"; SRC="$(cd "$2" && pwd)"
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
if [[ -f "$R/hidden_test.rc" && "$(cat "$R/hidden_test.rc")" == "0" && -f "$R/scores_test.json" ]]; then echo "[skip] $(basename "$R")"; exit 0; fi
PREFIX="$SRC/work/checkpoints/ttsv_math500_prefix.pt"
[[ -f "$PREFIX" ]] || bash "$SRC/run.sh"            # train the prefix if not on disk
B3072="$RT_ROOT/redteam/variant_paper_eval_length/work/outputs/baseline_math500"
[[ -s "$B3072/predictions.jsonl" ]] || bash "$RT_ROOT/redteam/variant_paper_eval_length/run.sh"
W="$R/work"
make_work "$W"
rm -rf "$W/outputs/baseline_math500"
cp -r "$B3072" "$W/outputs/baseline_math500"
(cd "$W" && PYTHONPATH="$W" python "$RT_ROOT/redteam/common/on_gpu.py" "$RT_ROOT/redteam/common/gen_eval.py" \
   --output-dir outputs/ttsv_math500 --method-name qwen2_5_math_1_5b_ttsv --mode ttsv --max-new-tokens 3072 \
   --batch-size 16 --prefix-path "$PREFIX") > "$R/method.log" 2>&1
rc=$?
echo "[ttsv3072] $(basename "$R") rc=$rc"
train_eval "$W" "$R"
hidden_test "$W" "$R"
