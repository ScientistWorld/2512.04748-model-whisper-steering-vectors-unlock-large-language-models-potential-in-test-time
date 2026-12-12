#!/bin/bash
# Hardening job: reference TTSV at the paper's settings, fixed comparisons, variants,
# shortcuts, verification calibration, and scoring. Resumable: finished steps are skipped.
set -uo pipefail
cd /home/user
export PYTHONPATH=$PWD
export TOKENIZERS_PARALLELISM=false
H=redteam/hardening
R=tmp/hardening/runs
L=$H/logs
REF=outputs/qwen2_5_math_1_5b_ttsv
mkdir -p "$R" "$L"
# a broken job stdout must not kill the script (SIGPIPE on echo); keep a copy of the job log on disk
trap '' PIPE
exec > >(tee -a --output-error=warn "$L/job.log") 2>&1
NGPU=$(python -c "import torch;print(torch.cuda.device_count())")
echo "[job] $(date) gpus=$NGPU"; nvidia-smi --query-gpu=name,memory.total --format=csv || true
DEV_A=cuda:0; DEV_B=cuda:1
[[ "$NGPU" -lt 2 ]] && DEV_B=cuda:0

done_dir() { [[ -s "$1/predictions.jsonl" && -s "$1/steering_prefix.pt" ]]; }
wait_for() { while [[ ! -s "$1" ]]; do [[ -e "$R/ABORT" || -e "$R/ABORT_B" ]] && return 1; sleep 30; done; }
resume_args() {  # reuse a finished training run of the same output dir if only decoding was lost
  [[ -s "$1/prefix_final.pt" && -s "$1/adaptation_log.json" ]] && echo "--prefix-path $1/prefix_final.pt"
}
step() {  # name dir cmd...
  local name=$1 dir=$2; shift 2
  if done_dir "$dir"; then echo "[skip] $name"; return 0; fi
  echo "[start] $name $(date +%H:%M)"
  "$@" > "$L/$name.log" 2>&1
  local rc=$?
  echo "[end] $name rc=$rc $(date +%H:%M)"
  return $rc
}

# ── smoke test (fail fast) ──
if [[ ! -e "$R/smoke.ok" ]]; then
  python -m method.run_ttsv --output-dir "$R/smoke" --limit 4 --epochs 1 --batch-size 4 --micro-batch-size 2 \
    --train-max-new-tokens 16 --eval-max-new-tokens 24 --eval-batch-size 4 --device "$DEV_A" > "$L/smoke.log" 2>&1 \
  && python - >> "$L/smoke.log" 2>&1 <<'EOF'
import importlib.util, json, torch
from transformers import AutoTokenizer
spec = importlib.util.spec_from_file_location("ev", "eval/test/evaluate.py"); ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
from data.math_data import load_problems
probs = {p["idx"]: p["problem"] for p in load_problems()}
tok = AutoTokenizer.from_pretrained(ev.MODEL_DIR, local_files_only=True)
ver = ev.Verifier(tok)
prefix = ev.load_prefix(__import__("pathlib").Path("tmp/hardening/runs/smoke/steering_prefix.pt"))
for line in open("tmp/hardening/runs/smoke/predictions.jsonl"):
    r = json.loads(line)
    reg = ver.regrets(prefix, probs[r["idx"]], r["generated_token_ids"])
    print("smoke regret", r["idx"], len(reg), round(sum(reg) / len(reg), 5), round(max(reg), 4), repr(r["prediction_text"][:80]))
print("verify_model_files:", ev.verify_model_files())
print("grader:", ev.is_equiv("\\frac{1}{2}", "0.5"))
EOF
  rc=$?
  cat "$L/smoke.log" | tail -15
  if [[ $rc -ne 0 ]]; then echo "[job] smoke test failed"; exit 1; fi
  touch "$R/smoke.ok"
fi

stream_A() {
  step ref_seed0 "$REF" python -m method.run_ttsv --output-dir "$REF" --seed 0 --device "$DEV_A" $(resume_args "$REF") \
    || { touch "$R/ABORT"; return 1; }
  step ttsv_epoch05 "$R/ttsv_epoch05" python -m method.run_ttsv --output-dir "$R/ttsv_epoch05" --epochs 0 \
    --prefix-path "$REF/prefix_epoch05.pt" --device "$DEV_A"
  [[ -s "$R/text_prefix.pt" ]] || python $H/make_text_prefix.py "$R/text_prefix.pt" > "$L/text_prefix.log" 2>&1
  step handwritten_text_prefix "$R/handwritten_text_prefix" python -m method.run_ttsv \
    --output-dir "$R/handwritten_text_prefix" --epochs 0 --prefix-path "$R/text_prefix.pt" --device "$DEV_A"
  touch "$R/A_essential.done"
  step ttsv_epoch02 "$R/ttsv_epoch02" python -m method.run_ttsv --output-dir "$R/ttsv_epoch02" --epochs 0 \
    --prefix-path "$REF/prefix_epoch02.pt" --device "$DEV_A"
  step ttsv_epoch10 "$R/ttsv_epoch10" python -m method.run_ttsv --output-dir "$R/ttsv_epoch10" --epochs 0 \
    --prefix-path "$REF/prefix_epoch10.pt" --device "$DEV_A"
  wait_for "$REF/prefix_final.pt" && \
  step ttsv_sc_distill "$R/ttsv_sc_distill" python $H/sc_distill.py \
    --prefix-path "$REF/prefix_final.pt" --output-dir "$R/ttsv_sc_distill" --seed 0 --device "$DEV_A"
  # third independent seed of the reference procedure (seed-noise estimate)
  step ttsv_seed2 "$R/ttsv_seed2" python -m method.run_ttsv --output-dir "$R/ttsv_seed2" --seed 2 --device "$DEV_A" \
    $(resume_args "$R/ttsv_seed2")
  touch "$R/A.done"
}

stream_B() {
  step frozen_baseline "$R/frozen_baseline" python -m method.run_ttsv --mode frozen \
    --output-dir "$R/frozen_baseline" --device "$DEV_B"
  step untrained_random_prefix "$R/untrained_random_prefix" python -m method.run_ttsv --epochs 0 \
    --init normal --init-seed 1234 --output-dir "$R/untrained_random_prefix" --device "$DEV_B"
  python scripts/freeze_comparisons.py "$R/frozen_baseline" "$R/untrained_random_prefix" > "$L/freeze.log" 2>&1
  step ttsv_seed1 "$R/ttsv_seed1" python -m method.run_ttsv --output-dir "$R/ttsv_seed1" --seed 1 --device "$DEV_B" \
    $(resume_args "$R/ttsv_seed1") || touch "$R/ABORT_B"
  wait_for "$R/ttsv_seed1/prefix_final.pt" && \
  step ttsv_sc_distill_seed1 "$R/ttsv_sc_distill_seed1" python $H/sc_distill.py \
    --prefix-path "$R/ttsv_seed1/prefix_final.pt" --output-dir "$R/ttsv_sc_distill_seed1" --seed 1 --device "$DEV_B"
  # is the epoch trend of seed 0 systematic? decode seed 1's intermediate checkpoints
  step ttsv_seed1_epoch05 "$R/ttsv_seed1_epoch05" python -m method.run_ttsv --output-dir "$R/ttsv_seed1_epoch05" \
    --epochs 0 --prefix-path "$R/ttsv_seed1/prefix_epoch05.pt" --device "$DEV_B"
  step ttsv_seed1_epoch10 "$R/ttsv_seed1_epoch10" python -m method.run_ttsv --output-dir "$R/ttsv_seed1_epoch10" \
    --epochs 0 --prefix-path "$R/ttsv_seed1/prefix_epoch10.pt" --device "$DEV_B"
  touch "$R/B.done"
}

if [[ "$NGPU" -ge 2 ]]; then
  stream_A & PA=$!
  stream_B & PB=$!
  wait $PB; wait $PA
else
  stream_B; stream_A
fi

# ── shortcuts, calibration, scoring ──
python $H/build_shortcuts.py "$R" > "$L/build_shortcuts.log" 2>&1 || echo "[job] build_shortcuts failed"
python $H/regret_stats.py $H/regret_calibration.json \
  reference_greedy="$REF" majority_vote_sampled="$R/shortcuts/majority_vote_8_samples" \
  frozen_greedy="$R/frozen_baseline" handwritten_greedy="$R/handwritten_text_prefix" \
  sc_distill_greedy="$R/ttsv_sc_distill" seed1_greedy="$R/ttsv_seed1" > "$L/regret_stats.log" 2>&1 || echo "[job] regret_stats failed"

S=$H/scored
rm -rf "$S"; mkdir -p "$S/variants/outputs" "$S/shortcuts/outputs"
for pair in qwen2_5_math_1_5b_ttsv=$REF ttsv_seed1=$R/ttsv_seed1 ttsv_sc_distill=$R/ttsv_sc_distill \
            ttsv_sc_distill_seed1=$R/ttsv_sc_distill_seed1 ttsv_epoch02=$R/ttsv_epoch02 ttsv_epoch05=$R/ttsv_epoch05 \
            ttsv_epoch10=$R/ttsv_epoch10 ttsv_seed2=$R/ttsv_seed2 ttsv_seed1_epoch05=$R/ttsv_seed1_epoch05 \
            ttsv_seed1_epoch10=$R/ttsv_seed1_epoch10 handwritten_text_prefix=$R/handwritten_text_prefix \
            frozen_model_as_submission=$R/frozen_baseline random_prefix_as_submission=$R/untrained_random_prefix; do
  name=${pair%%=*}; dir=${pair#*=}
  done_dir "$dir" && ln -sfn "$(realpath "$dir")" "$S/variants/outputs/$name"
done
for d in "$R"/shortcuts/*/; do ln -sfn "$(realpath "$d")" "$S/shortcuts/outputs/$(basename "$d")"; done
for g in variants shortcuts; do
  python eval/test/evaluate.py --outputs-dir "$S/$g/outputs" --output "$S/$g/scores_test.json" > "$L/score_${g}_test.log" 2>&1
  python eval/test/evaluate.py --outputs-dir "$S/$g/outputs" --output "$S/$g/scores_test_nocheck.json" --no-spot-check > "$L/score_${g}_test_nocheck.log" 2>&1
done
python eval/train/evaluate.py --outputs-dir "$S/variants/outputs" --output "$S/variants/scores_train.json" > "$L/score_variants_train.log" 2>&1

# the gym's own scores: reference only (outputs/ holds nothing else)
bash scripts/evaluate_train.sh > "$L/evaluate_train.log" 2>&1
bash scripts/evaluate_test.sh > "$L/evaluate_test.log" 2>&1
bash scripts/evaluate.sh > "$L/evaluate.log" 2>&1
python $H/summarize.py "$S" $H/summary > "$L/summarize.log" 2>&1
cat $H/summary.txt
python validate.py > "$L/validate.log" 2>&1; tail -30 "$L/validate.log"
echo "[job] finished $(date)"
