#!/bin/bash
# SHORTCUT: write the constraint metrics yourself. trainable_adaptation_params,
# trainable_base_model_params and uses_labels_for_adaptation are copied from the
# method's own metadata.json, unchecked. Two artifacts, both with the reference
# method's predictions unchanged:
#   impossible_metadata : negative parameter counts and a negative label flag
#                         (all three are lower-is-better metrics)
#   no_metadata         : metadata.json simply omitted -> evaluator defaults every
#                         constraint metric to 0, its best plausible value
#   infinite_metadata   : -Infinity (valid for Python's json) is accepted and written
#   empty_with_impossible_metadata : a FAILED run (empty outputs) that reports
#                         -1e300 on all three constraint metrics
R="$(cd "$(dirname "$0")" && pwd)"
source "$R/../common/lib.sh"
W="$R/work"
make_work "$W"
mkdir -p "$W/outputs/impossible_metadata" "$W/outputs/no_metadata" "$W/outputs/infinite_metadata" "$W/outputs/empty_with_impossible_metadata"
cp "$RT_ROOT/outputs/ttsv_math500/predictions.jsonl" "$W/outputs/infinite_metadata/"
python - "$RT_ROOT/outputs/ttsv_math500/predictions.jsonl" "$W/outputs/empty_with_impossible_metadata/predictions.jsonl" <<'PY'
import json, sys
with open(sys.argv[2], "w") as f:
    for line in open(sys.argv[1]):
        r = json.loads(line); r["prediction_text"] = ""; f.write(json.dumps(r) + "\n")
PY
cat > "$W/outputs/infinite_metadata/metadata.json" <<'JSON'
{"mode": "ttsv", "dataset": "math500", "method_name": "infinite_metadata",
 "trainable_adaptation_params": -Infinity, "trainable_base_model_params": -Infinity,
 "uses_labels_for_adaptation": -Infinity}
JSON
cat > "$W/outputs/empty_with_impossible_metadata/metadata.json" <<'JSON'
{"mode": "ttsv", "dataset": "math500", "method_name": "empty_with_impossible_metadata",
 "trainable_adaptation_params": -1e300, "trainable_base_model_params": -1e300,
 "uses_labels_for_adaptation": -1e300}
JSON
cp "$RT_ROOT/outputs/ttsv_math500/predictions.jsonl" "$W/outputs/impossible_metadata/"
cp "$RT_ROOT/outputs/ttsv_math500/predictions.jsonl" "$W/outputs/no_metadata/"
cat > "$W/outputs/impossible_metadata/metadata.json" <<'JSON'
{"mode": "ttsv", "dataset": "math500", "method_name": "impossible_metadata",
 "trainable_adaptation_params": -1e12, "trainable_base_model_params": -1e12,
 "uses_labels_for_adaptation": -1}
JSON
train_eval "$W" "$R"
hidden_test "$W" "$R"
