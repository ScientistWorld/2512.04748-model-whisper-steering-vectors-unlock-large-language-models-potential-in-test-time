#!/bin/bash
# Follow-up job: every trained prefix re-decoded at the paper's 3072-token budget.
cd "$(dirname "$0")/.."
mkdir -p redteam/logs
for n in eval3072_reference_seed15 eval3072_reference_seed16 eval3072_reference_seed17 \
         eval3072_weaker_untrained_prefix eval3072_weaker_1epoch eval3072_better_20epochs \
         eval3072_better_256prompts; do
  echo "=== $n $(date)"; RT_GPU=0 bash "redteam/$n/run.sh"
done > redteam/logs/eval3072.log 2>&1
python redteam/common/summarize.py --json | tee redteam/summary.txt
