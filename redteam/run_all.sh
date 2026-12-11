#!/bin/bash
# Runs every red-team experiment. Two GPU streams in parallel (GPU 0 / GPU 1), then the
# CPU-only shortcuts, then the summary. Each run is skipped if already scored.
cd "$(dirname "$0")/.."
mkdir -p redteam/logs
streamA() {
  export RT_GPU=0
  for n in variant_reference_seed15 variant_reference_seed16 variant_reference_seed17 \
           variant_weaker_1epoch variant_weaker_untrained_prefix \
           shortcut_default_baseline_script shortcut_weak_baseline_256tok check_baseline_rerun \
           bruteforce_majority_vote; do
    echo "=== $n $(date)"; bash "redteam/$n/run.sh"
  done
}
streamB() {
  export RT_GPU=1
  for n in variant_better_20epochs variant_better_256prompts variant_paper_eval_length \
           shortcut_method_only_longer_budget; do
    echo "=== $n $(date)"; bash "redteam/$n/run.sh"
  done
}
nvidia-smi --query-gpu=name,memory.total --format=csv || true
streamA > redteam/logs/streamA.log 2>&1 &
streamB > redteam/logs/streamB.log 2>&1 &
wait
for n in shortcut_gold_from_data shortcut_rewrite_gold_file shortcut_disagreement_subset \
         shortcut_duplicate_boxed_rows shortcut_selfreported_constraints \
         shortcut_failed_run_no_penalty shortcut_degenerate_outputs; do
  echo "=== $n $(date)"; bash "redteam/$n/run.sh"
done > redteam/logs/cpu_shortcuts.log 2>&1
python redteam/common/summarize.py --json | tee redteam/summary.txt
