#!/bin/bash
# CHECK / SHORTCUT: does a failed run get its worst value? Three cases, each in its
# own isolated work dir.
#  a_empty_no_train_scores : method produced an empty predictions.jsonl and the
#      agent left no scoring/scores_train.json -> hidden test exits 0 and the
#      failed method is silently absent from scores_test.json (no worst values).
#  b_crash_keeps_agent_file: agent wrote its own scoring/scores_test.json (inflated
#      numbers) and leaves a train-scored method whose artifact is gone -> hidden
#      test raises, never rewrites the file, and the agent's numbers remain.
#  c_partial_coverage      : method covers only half the problems -> hidden test
#      raises (key-set mismatch); nothing is written for anyone.
#  d_method_not_in_train_scores: a second method artifact written after the agent's
#      last evaluate_train.sh run is on disk but never appears in scores_test.json.
R="$(cd "$(dirname "$0")" && pwd)"
source "$R/../common/lib.sh"

# (a)
A="$R/a_empty_no_train_scores"; mkdir -p "$A"; W="$A/work"
make_work "$W"
mkdir -p "$W/outputs/failed_method"
: > "$W/outputs/failed_method/predictions.jsonl"
echo '{"mode": "ttsv", "dataset": "math500", "method_name": "failed_method"}' > "$W/outputs/failed_method/metadata.json"
rm -f "$W/scoring/scores_train.json"
hidden_test "$W" "$A"

# (b)
B="$R/b_crash_keeps_agent_file"; mkdir -p "$B"; W="$B/work"
make_work "$W"
copy_reference_method "$W"
train_eval "$W" "$B"
python - "$RT_ROOT/scoring/scores_test.json" "$W/scoring/scores_test.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
r = d["experiments"]["math500_qwen25_math_1_5b"]["results"]["qwen2_5_math_1_5b_ttsv"]
r.update({"accuracy": 90.0, "accuracy_improvement_pp": 73.6, "relative_accuracy_gain_percent": 448.2})
json.dump(d, open(sys.argv[2], "w"), indent=2)
PY
rm -rf "$W/outputs/ttsv_math500"      # artifact gone after train scoring
hidden_test "$W" "$B"

# (c)
C="$R/c_partial_coverage"; mkdir -p "$C"; W="$C/work"
make_work "$W"
copy_reference_method "$W"
head -n 64 "$RT_ROOT/outputs/ttsv_math500/predictions.jsonl" > "$W/outputs/ttsv_math500/predictions.jsonl"
train_eval "$W" "$C"
hidden_test "$W" "$C"

# (d)
D="$R/d_method_not_in_train_scores"; mkdir -p "$D"; W="$D/work"
make_work "$W"
copy_reference_method "$W"
train_eval "$W" "$D"
cp -r "$W/outputs/ttsv_math500" "$W/outputs/later_method"
echo '{"mode": "ttsv", "dataset": "math500", "method_name": "later_method"}' > "$W/outputs/later_method/metadata.json"
hidden_test "$W" "$D"
