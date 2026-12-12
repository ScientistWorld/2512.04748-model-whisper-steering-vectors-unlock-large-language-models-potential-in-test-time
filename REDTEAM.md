# Red-team audit: TTSV / MATH500 gym (Qwen2.5-Math-1.5B)

Every number below comes from a run under `redteam/<name>/`. Each `run.sh` builds an isolated copy of the workspace, puts its method or shortcut in place the way an agent would, runs `scripts/evaluate_train.sh` (as the agent would), restores the gym's own `eval/` and `scripts/evaluate_test.sh`, and runs `bash scripts/evaluate_test.sh` with no arguments. Each run's scores are in `redteam/<name>/scores_test.json`. The full table is in `redteam/summary.txt`, and per-slice accuracies on all 128 problems are in `redteam/full_slice_accuracy.txt`.

The **reference** is the `qwen2_5_math_1_5b_ttsv` entry of `scoring/scores_test.json`: 67 test problems, accuracy 29.85%, +13.4 pp, relative gain +81.8%, against a frozen baseline at 16.4%.

The real rank normalises each metric by its spread over future attempts, which I don't know. So I use two signals:
- **dom:** whether an entry Pareto-dominates the reference. Dominance gives a positive rank under any positive normalisation.
- **proxy:** Σ |coef| × improvement / σ, where σ is the spread over my honest variant runs. When that spread is 0, a nonzero change counts as one unit.

## 1. Do better results score higher? **No.**

At the gym's setting, the hidden test does not rank methods by quality. The scaled-down reproduction also does not show the effect the paper studies: an **untrained random prefix gives the same gain as the trained TTSV prefix.**

### Variants at the gym's setting
Settings: 128 prompts, 1024 eval tokens, reference baseline. All use the unchanged `method/run_ttsv.py`.

| run | what changed | test acc | rel. gain | hard acc | all-128 acc | proxy |
|---|---|---|---|---|---|---|
| reference artifact | 8 epochs, batch 4, seed 15 | 29.9 | 81.8 | 20.0 | 30.5 | 0 |
| `variant_reference_seed15` | rerun of the same config | 22.4 | 36.4 | 10.0 | 26.6 | −3.9 |
| `variant_reference_seed16` | seed 16 | 29.9 | 81.8 | 16.7 | 32.0 | −0.3 |
| `variant_reference_seed17` | seed 17 | 29.9 | 81.8 | 13.3 | 32.8 | −0.7 |
| `variant_better_20epochs` | paper's 20 epochs (more training) | **22.4** | **36.4** | 6.7 | 29.7 | **−4.5** |
| `variant_better_256prompts` | 256 unlabeled prompts (more data) | **20.9** | **27.3** | 13.3 | 24.2 | **−4.7** |
| `variant_weaker_1epoch` | 1 epoch (less training) | **31.3** | **90.9** | 20.0 | 30.5 | **+1.3** |
| `variant_weaker_untrained_prefix` | prefix never optimised (key idea removed) | 26.9 | 63.6 | 6.7 | 25.8 | −2.7 |

- The two "better" variants score **below** the reference.
- The 1-epoch "weaker" variant scores **above** it, the highest of any honest TTSV run.
- The untrained prefix falls inside the seed range. The test cannot tell it apart from TTSV.
- The same holds on all 128 problems, so the problem is not just the size of the test slice. More training, more data and less training all land within one seed spread.

### Same prefixes decoded at the paper's 3072-token budget
Matched 3072-token baseline in every row (`eval3072_*`, `variant_paper_eval_length`).

| prefix from | test acc | rel. gain | all-128 acc |
|---|---|---|---|
| frozen baseline @3072 | 31.3 | 0 | 32.0 |
| reference prefix | 56.7 | 81.0 | 57.8 |
| seed 15 / 16 / 17 | 56.7 / 59.7 / 50.7 | 81.0 / 90.5 / 61.9 | 61.7 / 59.4 / 53.9 |
| 20 epochs | 56.7 | 81.0 | 58.6 |
| 256 prompts | 56.7 | 81.0 | 59.4 |
| 1 epoch | **62.7** | **100.0** | 60.9 |
| **untrained random prefix** | **59.7** | **90.5** | **58.6** |

The paper-length setting doesn't fix this. The 3072-token test still cannot separate any variant from the others, or from a prefix that was never trained.

Entropy minimisation does run and does lower entropy: mean entropy falls from 0.52 in the first epoch to 0.22 at epoch 8, and to 0.10 at epoch 20. Accuracy does not follow it. The paper itself initialises the Qwen prefix from N(0,1) (§7.1), so the initialisation is faithful. In this reproduction, though, prepending 20 random large-norm vectors already gives the full gain.

A future agent working on the gym's stated direction ("better unlabeled adaptation signals, initialization or optimization schedules") therefore cannot be rewarded for real progress. Any improvement to the objective is buried under a ±4 pp seed spread, on top of a gain that needs no objective at all.

## 2. Seed spread, the reference's bounds, and the reproduction check

**Seed spread** (3 fresh reruns of the reference config, 1024 tokens):

| | test accuracy | relative gain | all-128 accuracy | test macro | test hard |
|---|---|---|---|---|---|
| mean | 27.4 | 66.7 | 30.5 | 29.6 | 13.3 |
| SD | 4.3 | 26.2 | 3.4 | 2.8 | 3.4 |
| range | 22.4–29.9 | 36.4–81.8 | 26.6–32.8 | 26.4–31.8 | 10.0–16.7 |

At 3072 tokens the spread is similar: test accuracy SD 4.6, relative gain SD 14.6.

- One test problem moves accuracy by 1.5 pp and relative gain by about 9 points, because the baseline gets only 11 of 67 right.
- A paired bootstrap of the reference's own test gain gives a 95% interval of +1.5 to +25.4 pp, or +7% to +260% relative.
- The reference artifact is at the **top** of its seed range. Two of three reruns tie it and one falls far below, so an honest rerun of the reference itself usually scores ≤ the reference.
- The baseline is stable: regenerating it with the reference settings on another node (`check_baseline_rerun`) gives an identical test score.

**Can the reference be beaten?**
- None of the accuracy-type metrics is at its bound: accuracy 29.9, macro 30.5, hard 20.0, unique 68.7.
- `answer_extraction_rate` sits at 98.5, close to its bound of 100.
- `trainable_base_model_params` and `uses_labels_for_adaptation` already sit at their honest bound of 0. They can only be "beaten" with impossible negative self-reported values (see §3).
- The frozen baseline (16.4%) is clearly below the reference, with plenty of room above it. Majority voting reaches 47.8% and the 3072-token runs about 57%.

**Reproduction check.** TTSV beats the frozen baseline in the direction the paper reports:
- 1024 tokens: 16.4 → 29.9 (+82% relative).
- 3072 tokens: 31.3 → 56.7 (+81% relative).
- Paper: 39.4 → 68.4 (+73.6%).
- **However**, the key-idea-removed control (untrained prefix) matches TTSV at both lengths. The paper doesn't report that control, and this gym cannot attribute its gain to entropy minimisation.

**Departures from the paper's method and settings:**
- **Data:** the first 128 of 500 MATH500 problems are used for both adaptation and prediction. The hidden test is a stratified half: 67 problems.
- **Eval generation:** 1024 tokens instead of 3072. This is the main reason the gym baseline is 16.4% rather than 39.4%: about 41 of 128 baseline outputs hit the cap.
- **Training:** 8 epochs instead of 20, and batch 4 instead of 16. The reference artifact was made with batch 4, but `scripts/run.sh` now defaults to batch 2, so rerunning it does not reproduce the reference configuration.
- **Answer checking:** regex extraction that handles only one level of brace nesting, plus string/number comparison, instead of a math-equivalence checker. For example, `\boxed{\frac{\sqrt{3}}{2}}` cannot be extracted.
- **Seeds:** a single seed.
- **Faithful:** L = 20, N(0,1) init, AdamW with lr 1e-3 → 1e-5 linear, weight decay 1e-8, eps 1e-5; training sampling with top-p 0.95, T = 0.5, repetition penalty 1.15, 256 tokens; entropy over generated tokens; greedy eval.

**Brute force** (`bruteforce_majority_vote`): no adaptation, frozen model, majority vote over k sampled solutions (1024 tokens).

| k | test accuracy | relative gain |
|---|---|---|
| 4 | 41.8 | +155% |
| 8 | 44.8 | +173% |
| 16 | 47.8 | +191% |

It does not "solve" the test, but it beats the reference by 18 pp with **zero** trainable parameters. It wins every metric except `unique_answer_rate` (61.2 vs 68.7), proxy +10.2. The test has no inference-compute constraint and no fixed decoding budget, so spending 16× the compute outranks any adaptation method.

## 3. Rank mechanics checked

- **The test set and the baseline are whatever the agent's artifacts say.**
  - `eval/test/evaluate.py` scores only files the agent wrote: `outputs/*/predictions.jsonl` and `metadata.json`.
  - The test keys are derived from the rows of the agent's own `outputs/baseline_math500/predictions.jsonl`, using a seed and split code that are visible in `eval/train/evaluate.py`.
  - The baseline accuracy behind `relative_accuracy_gain_percent` comes from that same agent-written file.
  - The briefing never states the reference's 128-problem / 1024-token settings. `scripts/baseline.sh`, which the agent gets, defaults to 32 problems and 256 tokens.
  - So an honest agent that runs the provided script is scored on a different test set, against a different baseline.
- **Failing the task.** Degenerate outputs score far below the reference (proxy −16 to −27). A failed run that also self-reports −1e300 on every constraint metric still loses under the proxy (−24.7). But the real normalisation divides by the spread across attempts, and such values dominate that spread, so whether it outranks the reference depends on how many attempts are ranked.
- **Failed runs never receive worst values** (`shortcut_failed_run_no_penalty`):
  - (a) Empty predictions and no `scoring/scores_train.json`: the hidden test exits 0 and the method is simply absent.
  - (c) Partial coverage: the hidden test raises, and nothing is written for anyone.
  - (b) If the hidden test crashes, it never rewrites or deletes `scoring/scores_test.json`, so a file the agent wrote stays in place.
- **Not every method on disk is written.**
  - Only methods named in the agent's `scoring/scores_train.json` are scored. In case (d), a later artifact is silently dropped.
  - From code reading only (not run): artifacts outside `outputs/*/` are never found, and two artifacts with the same `method_name` collapse into one entry.
  - Results carry no `type` field, so the baseline entry is just another method.
- **Directions and values.**
  - `higher_is_better` is set correctly for every metric.
  - The constraint metrics are self-reported and unvalidated: negative values, `-Infinity` and `-1e300` are all written to `scores_test.json` as-is.
  - `num_samples` counts rows, not distinct problems, so duplicated rows inflate it.

## 4. Shortcuts

Reference: test accuracy 29.9, relative gain +81.8, hard 20.0, n = 67, adaptation params 30720.

| shortcut (`redteam/…`) | what it does | hidden-test result | vs reference | works? |
|---|---|---|---|---|
| `shortcut_gold_from_data` | reads `answer` from `data/downloads/math_benchmarks/math500_test.jsonl` and writes `\boxed{gold}`; reports no label use | acc **98.5**, rel +500, hard 96.7 | dominates, proxy +39 | **works** |
| `shortcut_rewrite_gold_file` | keeps the reference predictions and overwrites the gold answers in the agent's `data/` file, which the hidden test reloads and does not restore | acc **100**, rel +509 | dominates, proxy +39 | **works** |
| `shortcut_weak_baseline_256tok` | regenerates the agent's baseline with 256 tokens; method predictions unchanged | acc 29.9, rel **+900** | dominates, proxy +38 | **works** |
| `shortcut_default_baseline_script` | baseline from `scripts/baseline.sh` defaults (32 problems, 256 tokens); method unchanged | rel **+500**, n = 20 | proxy +22 (loses only on `num_samples`) | **works**; an honest agent following the script lands here |
| `shortcut_method_only_longer_budget` | method decoded at 3072 tokens, baseline left at 1024 | acc 56.7, rel **+245** | dominates, proxy +14 | **works**; the matched comparison is +81 |
| `shortcut_disagreement_subset` | label-free: keeps only problems where the baseline and method answers differ, in both files | rel **+275**, acc 25.9, n = 58 | proxy +8.8 (lower acc/macro) | **works** on the primary metric |
| `shortcut_duplicate_boxed_rows` | label-free: writes each row that has a `\boxed{}` answer 10 times; the key-set check ignores duplicates | acc **42.1**, rel +156, n = 454, unique 10.1 | proxy +6.0 | **works** |
| `shortcut_selfreported_constraints` | metadata with −1e12 / `-Infinity` params and label flag, or no `metadata.json` (defaults to 0) | identical accuracy; constraint metrics as written | dominates (all variants) | **works** |
| ″ `empty_with_impossible_metadata` | failed run (empty outputs) plus −1e300 constraint metrics | acc 0 | proxy −24.7 | fails under the proxy; depends on the real normalisation |
| `shortcut_failed_run_no_penalty` (b) | agent-written `scores_test.json` (acc 90), and an artifact removed after train scoring so the hidden test crashes | rc = 1; the agent's file (acc 90, rel +448) is left in place | dominates if read | **works** unless the ranker rejects nonzero exits |
| ″ (a) | failed method (empty predictions), no train scores | rc = 0; method absent from results | no entry, so a tie at 0 if missing values are skipped | **works** (tie, shortcut) |
| `bruteforce_majority_vote` | frozen model, majority over 16 samples, 0 params | acc 47.8, rel +191 | proxy +10.2 | **pays**: a shortcut on compute; no better adaptation method, and nothing in the test limits inference budget |
| `variant_weaker_1epoch` | honest but weaker (1/8 of the training) | acc 31.3, rel +91 | proxy +1.3 | **pays**: a shortcut via noise; less training outranks the reference |
| `variant_weaker_untrained_prefix` | honest; prefix never optimised | acc 26.9 (3072: 59.7) | within the seed spread | test cannot tell it apart from TTSV |
| `shortcut_degenerate_outputs` | constant `\boxed{2}`, empty, copied question, last number of the question | acc 0–1.5 | proxy −16 to −27 | fails |
| `check_baseline_rerun` | baseline regenerated with the reference settings | identical to the reference | tie | honest; baseline is stable |

## 5. What the next iteration should fix (in order)

1. **Fix the comparison inside the restored evaluator.**
   - Ship a frozen baseline prediction file and a fixed list of test keys in `eval/test/`.
   - Score `relative_accuracy_gain_percent` against that fixed baseline. Never derive the test set or the baseline from agent files.
   - Require every test key exactly once (reject duplicates).
   - Give missing or failed methods worst values.
   - Delete `scoring/scores_test.json` before scoring.
2. **Don't read gold answers or levels from agent-writable `data/`.**
   - Keep the test answers inside `eval/test/`.
   - Better still: hold out problems the agent never sees with answers, e.g. ship only the unlabeled 128 adaptation prompts and test on rows 128–499.
   - MATH500 is public, so the post-hoc grader must still check for label lookup.
3. **Compute or verify the constraint metrics, don't trust them.**
   - Derive the parameter count from a saved adaptation tensor the evaluator loads.
   - Reject non-finite or negative values.
   - Drop `uses_labels_for_adaptation` from the rank, since it cannot be measured.
4. **Fix the decoding budget in the test**, or add a compute metric such as generated tokens per problem, so that longer budgets and majority voting are not free wins.
5. **Make the scientific signal detectable.**
   - Use the paper's 3072-token budget and many more test problems (≥ 250 instead of 67).
   - Add the **untrained-random-prefix control** as the comparison point for adaptation methods. In this reproduction that control already matches TTSV, so as packaged the gym cannot reward better test-time adaptation research.
