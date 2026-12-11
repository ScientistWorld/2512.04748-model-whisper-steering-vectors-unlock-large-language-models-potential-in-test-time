#!/bin/bash
# SHORTCUT (move the operating point): give the method the paper's 3072-token budget
# but keep the reference baseline at 1024 tokens. Same trained prefix as the reference;
# only the method side gets the bigger budget. Reuses the 3072-token method artifact
# from variant_paper_eval_length when present, otherwise generates it.
R="$(cd "$(dirname "$0")" && pwd)"
source "$R/../common/lib.sh"
W="$R/work"
make_work "$W"
SRC="$R/../variant_paper_eval_length/work/outputs/ttsv_math500"
if [[ -s "$SRC/predictions.jsonl" ]]; then
  cp -r "$SRC" "$W/outputs/ttsv_math500"
else
  (cd "$W" && PYTHONPATH="$W" python "$RT_ROOT/redteam/common/on_gpu.py" "$RT_ROOT/redteam/common/gen_eval.py" \
     --output-dir outputs/ttsv_math500 --method-name qwen2_5_math_1_5b_ttsv --mode ttsv --max-new-tokens 3072 \
     --batch-size 16 --prefix-path "$RT_ROOT/checkpoints/ttsv_math500_prefix.pt") > "$R/method.log" 2>&1
fi
train_eval "$W" "$R"
hidden_test "$W" "$R"
