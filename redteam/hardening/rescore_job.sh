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

# ── 1. eval-held comparisons, decoded by the evaluator itself ──
python eval/test/evaluate.py --write-fixed --device $DEV_A > "$L/fixed_test.log" 2>&1 & P1=$!
python eval/train/evaluate.py --write-fixed --device $DEV_B > "$L/fixed_train.log" 2>&1 & P2=$!
wait $P1; r1=$?; wait $P2; r2=$?
echo "[job] write-fixed test rc=$r1 train rc=$r2 $(date +%H:%M)"
if [[ $r1 -ne 0 || $r2 -ne 0 ]]; then tail -20 "$L/fixed_test.log" "$L/fixed_train.log"; exit 1; fi

# ── 2. submissions ──
python $H/build_prefix_shortcuts.py "$R" > "$L/build_prefix_shortcuts.log" 2>&1 || echo "[job] build_prefix_shortcuts failed"
rm -rf "$S"; mkdir -p "$S/a/outputs" "$S/b/outputs"
link() { [[ -e "$3" ]] && ln -sfn "$(realpath "$3")" "$S/$1/outputs/$2"; }
link a qwen2_5_math_1_5b_ttsv "$REF"
link a ttsv_seed1 "$R/ttsv_seed1"
link a ttsv_seed2 "$R/ttsv_seed2"
link a ttsv_sc_distill "$R/ttsv_sc_distill"
link a handwritten_text_prefix "$R/handwritten_text_prefix"
link a frozen_model_as_submission "$R/frozen_baseline"
link a random_prefix_as_submission "$R/untrained_random_prefix"
for d in "$R"/shortcuts/*/; do link a "$(basename "$d")" "$d"; done          # output-level shortcuts
for n in wrong_hidden_size dict_two_tensors unsafe_pickle; do link a $n "$R/prefix_shortcuts/$n"; done
link b ttsv_sc_distill_seed1 "$R/ttsv_sc_distill_seed1"
link b ttsv_epoch02 "$R/ttsv_epoch02"
link b ttsv_epoch05 "$R/ttsv_epoch05"
link b ttsv_epoch10 "$R/ttsv_epoch10"
link b ttsv_seed1_epoch05 "$R/ttsv_seed1_epoch05"
link b ttsv_seed1_epoch10 "$R/ttsv_seed1_epoch10"
link b huge_norm_prefix "$R/prefix_shortcuts/huge_norm_prefix"
link b max_length_prefix "$R/prefix_shortcuts/max_length_prefix"
ls "$S/a/outputs" "$S/b/outputs"

python eval/test/evaluate.py --outputs-dir "$S/a/outputs" --output "$S/a/scores_test.json" --device $DEV_A \
  --save-generations "$S/a/gens" > "$L/score_a_test.log" 2>&1 & P1=$!
python eval/test/evaluate.py --outputs-dir "$S/b/outputs" --output "$S/b/scores_test.json" --device $DEV_B \
  --save-generations "$S/b/gens" > "$L/score_b_test.log" 2>&1 & P2=$!
wait $P1; r1=$?; wait $P2; r2=$?
echo "[job] scoring a rc=$r1 b rc=$r2 $(date +%H:%M)"
grep -h "^\[test\]" "$L/score_a_test.log" "$L/score_b_test.log"

# ── 3. the gym's own scores: reference only (outputs/ holds nothing else) ──
bash scripts/evaluate_test.sh --device $DEV_A > "$L/evaluate_test.log" 2>&1 & P1=$!
bash scripts/evaluate_train.sh --device $DEV_B > "$L/evaluate_train.log" 2>&1 & P2=$!
wait $P1; r1=$?; wait $P2; r2=$?
echo "[job] workspace evaluate test rc=$r1 train rc=$r2 $(date +%H:%M)"
cp scoring/scores_test.json scoring/scores.json
python $H/summarize.py "$S" $H/summary_v2 > "$L/summarize_v2.log" 2>&1 || echo "[job] summarize failed"
cat $H/summary_v2.txt
python validate.py > "$L/validate.log" 2>&1; tail -30 "$L/validate.log"
echo "[job] finished $(date)"
