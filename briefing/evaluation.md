# Evaluation

The hidden test (`scripts/evaluate_test.sh`, no arguments) scores every `outputs/<name>/` directory on
disk and writes `scoring/scores_test.json`; `scripts/evaluate_train.sh` does the same on the
200-problem development split and writes `scoring/scores_train.json`. Both evaluators live in
`eval/` and hold everything that defines the measurement:

- **Problems and answers**: 300 held-out MATH500 problems (stratified by subject x difficulty
  level) with their answers in `eval/test/`; the development split's 200 in `eval/train/`.
- **Inference**: the evaluator decodes every problem itself with the pinned frozen model (file
  hashes checked) in bfloat16, the submitted vectors prepended to the embedded prompt, greedy,
  at most 3072 new tokens, stopping at the chat end-of-turn token, problems batched 100 at a time
  in a fixed order. Submitted text or token outputs are ignored. Scoring one submission takes
  roughly 5-10 minutes on one GPU (CPU works but is very slow).
- **Grading**: the last `\boxed{...}` in the output (or, failing that, the last number) is compared
  with the reference answer after MATH-style normalisation and a symbolic/numeric equivalence check.
- **Fixed comparisons**, decoded once by the same evaluator code and stored in `eval/<split>/`:
  the frozen model with no vectors (`qwen2_5_math_1_5b_baseline`) and the same model with 20
  untrained N(0,1) vectors (`untrained_random_prefix`, tensor stored as `random_prefix_control.pt`).

Metrics (each submission; direction in parentheses):
- `relative_accuracy_gain_percent` (higher; primary): accuracy gain over the frozen-model baseline,
  relative to the baseline's accuracy.
- `accuracy_improvement_pp` (higher), `accuracy` (higher).
- `improvement_over_random_prefix_pp` (higher): gain over the untrained-vector control.
- `subject_macro_accuracy` (higher), `hard_level_accuracy` (higher, levels 4-5).
- `answer_extraction_rate` (higher), `unique_answer_rate` (higher): guards against malformed or
  collapsed answers.
- `trainable_adaptation_params` (lower): `L x 1536`, read from the submitted tensor.

A submission fails if `steering_prefix.pt` is missing, cannot be loaded as plain tensors, has the
wrong shape, more than 64 vectors, or non-finite values (also after casting to bfloat16), or if
decoding it crashes. A failed submission receives the worst value of every metric (accuracy 0,
relative gain -100, 64 x 1536 parameters). The output file is deleted before scoring, so stale
scores never survive a failed run.
