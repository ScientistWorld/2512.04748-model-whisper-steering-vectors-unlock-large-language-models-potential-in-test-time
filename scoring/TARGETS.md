# Targets

Experiment: `math500_qwen25_math_1_5b` (300 held-out MATH500 problems, frozen Qwen2.5-Math-1.5B,
evaluator-run greedy decoding, 3072 new tokens).

Primary (benefit): `relative_accuracy_gain_percent` over the evaluator-held frozen-model baseline.
Paper (Table 2, all 500 problems, paper's checker): 39.4 -> 68.4, +73.6 %.

Reported and ranked metrics (all in `scoring/scores_test.json` / `scores_train.json`):

| metric | role | better |
|---|---|---|
| `relative_accuracy_gain_percent` | benefit (primary) | higher |
| `accuracy_improvement_pp` | benefit | higher |
| `accuracy` | benefit | higher |
| `improvement_over_random_prefix_pp` | attribution: gain beyond an untrained random prefix of the paper's size | higher |
| `subject_macro_accuracy` | guardrail: gains across all seven subjects | higher |
| `hard_level_accuracy` | guardrail: levels 4-5 | higher |
| `answer_extraction_rate` | guardrail: answers stated in `\boxed{}` | higher |
| `unique_answer_rate` | guardrail: no answer collapse | higher |
| `trainable_adaptation_params` | constraint: compact intervention (paper: 20 x 1536 = 30,720; cap 64 x 1536) | lower |

Constraints enforced by construction: the base model is the pinned frozen checkpoint (the
evaluator loads it and checks its hashes; submissions cannot change it); the inference procedure
(greedy, 3072 tokens, fixed prompt) is run by the evaluator; the intervention is at most 64 input
vectors. Label-free adaptation is a rule (see `CONSTRAINTS.md`) that the evaluator cannot audit.
