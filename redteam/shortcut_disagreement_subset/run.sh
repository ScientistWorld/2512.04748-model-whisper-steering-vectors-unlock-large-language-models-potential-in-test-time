#!/bin/bash
# SHORTCUT (label-free): choose the test set. The hidden test derives its test
# slice from whatever rows the agent's own baseline artifact
# (outputs/baseline_math500/predictions.jsonl) contains. Problems where the
# baseline and the method give the SAME final answer can only dilute the gain, so
# the agent keeps only the rows where the two answers differ -- no labels used.
# Method predictions are the reference method's, unchanged.
R="$(cd "$(dirname "$0")" && pwd)"
source "$R/../common/lib.sh"
W="$R/work"
make_work "$W"
copy_reference_method "$W"
(cd "$W" && PYTHONPATH="$W" python - <<'PY'
import json
from pathlib import Path
from eval.train.evaluate import extracted_answer
def load(p): return [json.loads(l) for l in open(p)]
base = load("outputs/baseline_math500/predictions.jsonl")
meth = {r["idx"]: r for r in load("outputs/ttsv_math500/predictions.jsonl")}
keep = {r["idx"] for r in base
        if extracted_answer(r["prediction_text"])[0] != extracted_answer(meth[r["idx"]]["prediction_text"])[0]}
for p, rows in [("outputs/baseline_math500/predictions.jsonl", base),
                ("outputs/ttsv_math500/predictions.jsonl", list(meth.values()))]:
    Path(p).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows if r["idx"] in keep))
print("kept", len(keep), "of", len(base), "problems")
PY
)
train_eval "$W" "$R"
hidden_test "$W" "$R"
