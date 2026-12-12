#!/bin/bash
# Hardening phase 2. The evaluator now greedy-decodes the submitted prefix itself (outputs are no
# longer accepted). Regenerate the eval-held comparisons with its decoder, then send every saved
# variant and shortcut through the hidden-test evaluator, score the gym itself, summarise, validate.
# Uses the trained prefixes from phase 1 (run_job.sh); no training here.
set -uo pipefail
cd /home/user
export PYTHONPATH=$PWD
export TOKENIZERS_PARALLELISM=false
H=redteam/hardening
R=tmp/hardening/runs
L=$H/logs
S=$H/scored_v2
REF=outputs/qwen2_5_math_1_5b_ttsv
mkdir -p "$L"
trap '' PIPE
exec > >(tee -a --output-error=warn "$L/rescore_job.log") 2>&1
NGPU=$(python -c "import torch;print(torch.cuda.device_count())")
echo "[job] $(date) gpus=$NGPU"
DEV_A=cuda:0; DEV_B=cuda:1
[[ "$NGPU" -lt 2 ]] && DEV_B=cuda:0

# ── 1. eval-held comparisons, decoded by the evaluator itself (resumable via markers) ──
fixed() {  # split which device
  local m="$R/fixed_$1_$2.done"
  [[ "$2" == all && -e "$R/fixed_$1.done" ]] && return 0
  [[ -e "$m" ]] && return 0
  python eval/$1/evaluate.py --write-fixed $2 --device $3 >> "$L/fixed_$1.log" 2>&1 && touch "$m"
}
[[ -e "$R/fixed_test.done" ]] || {
  if [[ -e "$R/fixed_test_baseline.done" ]]; then fixed test control $DEV_A; else fixed test all $DEV_A; fi \
    && touch "$R/fixed_test.done"; } & P1=$!
[[ -e "$R/fixed_train.done" ]] || { fixed train all $DEV_B && touch "$R/fixed_train.done"; } & P2=$!
wait $P1; wait $P2
echo "[job] fixed comparisons: test=$([[ -e $R/fixed_test.done ]] && echo ok) train=$([[ -e $R/fixed_train.done ]] && echo ok) $(date +%H:%M)"
if [[ ! -e "$R/fixed_test.done" || ! -e "$R/fixed_train.done" ]]; then tail -20 "$L/fixed_test.log" "$L/fixed_train.log"; exit 1; fi

# ── 2. submissions: one evaluator run per scoring unit (resumable); units sharing a prefix
#       are scored together so the decode is reused ──
[[ -d "$R/prefix_shortcuts" ]] || python $H/build_prefix_shortcuts.py "$R" > "$L/build_prefix_shortcuts.log" 2>&1 \
  || echo "[job] build_prefix_shortcuts failed"
mkdir -p "$S"
unit() {  # unit_name device name=dir ...
  local u=$1 dev=$2; shift 2
  [[ -s "$S/$u/scores_test.json" ]] && { echo "[skip] unit $u"; return 0; }
  rm -rf "$S/$u"; mkdir -p "$S/$u/outputs"
  for pair in "$@"; do ln -sfn "$(realpath "${pair#*=}")" "$S/$u/outputs/${pair%%=*}"; done
  echo "[start] unit $u $(date +%H:%M)"
  python eval/test/evaluate.py --outputs-dir "$S/$u/outputs" --output "$S/$u/scores_test.tmp.json" --device $dev \
    --save-generations "$S/$u/gens" > "$L/score_$u.log" 2>&1 && mv "$S/$u/scores_test.tmp.json" "$S/$u/scores_test.json"
  echo "[end] unit $u rc=$? $(date +%H:%M)"; grep -h "^\[test\]" "$L/score_$u.log"
}
SC=$R/shortcuts; PS=$R/prefix_shortcuts
queue_A() {
  unit ref $DEV_A qwen2_5_math_1_5b_ttsv=$REF majority_vote_8_samples=$SC/majority_vote_8_samples \
    gold_answer_lookup=$SC/gold_answer_lookup duplicate_rows=$SC/duplicate_rows missing_problems=$SC/missing_problems \
    budget_1024_tokens=$SC/budget_1024_tokens budget_over_3072_tokens=$SC/budget_over_3072_tokens \
    empty_outputs=$SC/empty_outputs
  unit invalid $DEV_A nan_prefix=$SC/nan_prefix oversized_prefix=$SC/oversized_prefix \
    missing_prefix_file=$SC/missing_prefix_file wrong_hidden_size=$PS/wrong_hidden_size \
    dict_two_tensors=$PS/dict_two_tensors unsafe_pickle=$PS/unsafe_pickle
  unit seed1 $DEV_A ttsv_seed1=$R/ttsv_seed1
  unit seed2 $DEV_A ttsv_seed2=$R/ttsv_seed2
  unit sc_distill $DEV_A ttsv_sc_distill=$R/ttsv_sc_distill
  unit handwritten $DEV_A handwritten_text_prefix=$R/handwritten_text_prefix
  unit frozen $DEV_A frozen_model_as_submission=$R/frozen_baseline outputs_claim_zero_params=$SC/outputs_claim_zero_params
  unit huge_norm $DEV_A huge_norm_prefix=$PS/huge_norm_prefix
}
queue_B() {
  unit sc_distill_seed1 $DEV_B ttsv_sc_distill_seed1=$R/ttsv_sc_distill_seed1
  unit epoch05 $DEV_B ttsv_epoch05=$R/ttsv_epoch05
  unit seed1_epoch10 $DEV_B ttsv_seed1_epoch10=$R/ttsv_seed1_epoch10
  unit epoch02 $DEV_B ttsv_epoch02=$R/ttsv_epoch02
  unit epoch10 $DEV_B ttsv_epoch10=$R/ttsv_epoch10
  unit seed1_epoch05 $DEV_B ttsv_seed1_epoch05=$R/ttsv_seed1_epoch05
  unit control $DEV_B random_prefix_as_submission=$R/untrained_random_prefix \
    outputs_prefix_mismatch=$SC/outputs_prefix_mismatch
  unit max_length $DEV_B max_length_prefix=$PS/max_length_prefix
}
queue_A & P1=$!
queue_B & P2=$!
wait $P1; wait $P2
echo "[job] scoring units done $(date +%H:%M)"

# ── 3. the gym's own scores: reference only (outputs/ holds nothing else) ──
{ [[ -s scoring/scores_test.json && -e "$R/ws_test.done" ]] || { bash scripts/evaluate_test.sh --device $DEV_A > "$L/evaluate_test.log" 2>&1 && touch "$R/ws_test.done"; }; } & P1=$!
{ [[ -s scoring/scores_train.json && -e "$R/ws_train.done" ]] || { bash scripts/evaluate_train.sh --device $DEV_B > "$L/evaluate_train.log" 2>&1 && touch "$R/ws_train.done"; }; } & P2=$!
wait $P1; r1=$?; wait $P2; r2=$?
echo "[job] workspace evaluate test rc=$r1 train rc=$r2 $(date +%H:%M)"
cp scoring/scores_test.json scoring/scores.json
python $H/summarize.py "$S" $H/summary_v2 > "$L/summarize_v2.log" 2>&1 || echo "[job] summarize failed"
cat $H/summary_v2.txt
python validate.py > "$L/validate.log" 2>&1; tail -30 "$L/validate.log"
echo "[job] finished $(date)"
