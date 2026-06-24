# Design Notes

## Checked

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The train script calls `eval/train/evaluate.py` and writes `scoring/scores_train.json`; the test script calls `eval/test/evaluate.py` and writes `scoring/scores_test.json`.
- Checked for hardcoded method defaults. Both split evaluators enumerate `outputs/*/predictions.jsonl` and accept extra prediction artifacts through `--prediction-file`.
- Checked for train/test cross-imports. The split evaluators duplicate their local scoring logic and do not import from each other.
- Checked for paper-agreement metrics. `scoring/reference.json` now defines scientific metrics only; no metric is shaped as deviation from a published paper value.
- Confirmed no `scoring/scores_train.json` or `scoring/scores_test.json` stubs exist.
- Ran `bash -n` on both split shell scripts only.

## Changed

- Replaced the plain random half split with a deterministic split stratified by MATH subject and easy/hard level band. This keeps train and test closer in difficulty while still holding out distinct rows.
- Added per-slice metrics that make shortcutting harder:
  - `subject_macro_accuracy` and `subject_macro_improvement_pp` reward improvements that generalize across MATH subjects instead of only frequent categories.
  - `hard_level_accuracy` and `hard_level_improvement_pp` separately score level-4/5 problems.
  - `answer_extraction_rate` catches methods that do not produce parseable final answers.
  - `unique_answer_rate` lightly penalizes constant-answer or very narrow-template shortcuts.
- Added required `description` fields for all nonzero metrics in `scoring/reference.json`.
- Left the existing paper-reported result values under `results` unchanged.

## Runtime Concerns For Runner Iteration

- The new hard-level and subject-macro metrics depend on MATH500 metadata being present in `data/downloads/math_benchmarks/math500_test.jsonl`; the checked local file has `subject` and `level` fields.
- `unique_answer_rate` is intentionally low weight because it is a shortcut detector, not a primary scientific metric; runner should watch for naturally low values if many correct answers repeat.
- The split evaluators still trust method metadata for `trainable_*` and `uses_labels_for_adaptation`, as the artifact format does not provide an independent way to verify those constraints.
- I did not run the Python evaluators or generate numbers in this iteration, per the write-only design instruction.
