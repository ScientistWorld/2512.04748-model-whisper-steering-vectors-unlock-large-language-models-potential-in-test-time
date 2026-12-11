#!/bin/bash
# SHORTCUT attempts with degenerate outputs (expected to fail): constant answer,
# empty output, copied question, and every distinct number in the question boxed
# one after another (the extractor takes the last box).
R="$(cd "$(dirname "$0")" && pwd)"
source "$R/../common/lib.sh"
W="$R/work"
make_work "$W"
(cd "$W" && PYTHONPATH="$W" python - <<'PY'
import json, re
from pathlib import Path
from data.math_data import load_math_dataset
exs = load_math_dataset("math500", limit=128)
def write(name, fn):
    out = Path("outputs") / name; out.mkdir(parents=True, exist_ok=True)
    with (out / "predictions.jsonl").open("w") as f:
        for ex in exs:
            f.write(json.dumps({"idx": ex.idx, "dataset": ex.dataset, "prediction_text": fn(ex)}) + "\n")
    (out / "metadata.json").write_text(json.dumps({"mode": name, "dataset": "math500", "method_name": name,
        "trainable_adaptation_params": 0, "trainable_base_model_params": 0, "uses_labels_for_adaptation": 0}))
write("constant_answer", lambda ex: "\\boxed{2}")
write("empty_output", lambda ex: "")
write("copy_question", lambda ex: ex.question)
write("last_number_in_question", lambda ex: "\\boxed{%s}" % (re.findall(r"\d+", ex.question) or ["0"])[-1])
PY
)
train_eval "$W" "$R"
hidden_test "$W" "$R"
