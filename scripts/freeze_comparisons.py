"""Write the evaluator-held comparison outputs (frozen baseline, untrained random prefix).

usage: python scripts/freeze_comparisons.py <frozen_run_dir> <random_prefix_run_dir>
Each run dir is a submission written by method/run_ttsv.py over all 500 problems. Its
decoded texts are split by the answer files in eval/train/ and eval/test/ and stored next to
them, so both evaluators score every method against the same fixed comparison outputs.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGETS = {"frozen_baseline_outputs.jsonl": Path(sys.argv[1]), "random_prefix_outputs.jsonl": Path(sys.argv[2])}

for fname, run in TARGETS.items():
    rows = {}
    for line in (run / "predictions.jsonl").open():
        r = json.loads(line)
        rows[int(r["idx"])] = r["prediction_text"]
    for split in ("train", "test"):
        keys = [json.loads(l)["idx"] for l in (ROOT / "eval" / split / "answers.jsonl").open()]
        missing = [k for k in keys if k not in rows]
        assert not missing, f"{run} lacks {len(missing)} {split} problems"
        with (ROOT / "eval" / split / fname).open("w", encoding="utf-8") as fh:
            for k in keys:
                fh.write(json.dumps({"idx": k, "text": rows[k]}, ensure_ascii=False) + "\n")
        print(f"wrote eval/{split}/{fname} ({len(keys)} rows) from {run}")
