# Hardening report: TTSV / MATH500 gym (frozen Qwen2.5-Math-1.5B)

The red-team audit (`REDTEAM.md`) found that the old hidden test did not rank methods by quality.
It also showed that an untrained random prefix matched trained TTSV, and that almost every number
could be set by the agent: test keys, baseline, gold answers, constraint metrics and decoding budget.

This iteration rebuilt the reproduction at the paper's settings and rebuilt the hidden test around it.

**Where the numbers come from:**
- Every "after" number is from `eval/test/evaluate.py` (the hidden test) on its 300 held-out problems.
- Per-run results are in `redteam/hardening/scored_v2/<unit>/scores_test.json`.
- The full table, with paired bootstraps against the reference, is in `redteam/hardening/summary_v2.txt`.
- Pairwise comparisons not involving the reference were computed with the same bootstrap from the evaluator's saved decodes.
- The training runs come from `redteam/hardening/run_job.sh` and the scoring from `redteam/hardening/rescore_job.sh`.
- "Before" numbers are from `REDTEAM.md`: old gym, 67 test problems, 1024 tokens.
- "Interim" numbers are from this iteration's first evaluator design (output submission plus a teacher-forced greedy check): `redteam/hardening/summary_phase1.txt`.

## 0. What changed

**Reproduction (method side).** The old reproduction was not faithful.
- Two numerics bugs:
  - eager-attention bf16 decoding corrupted generations;
  - decoding never stopped at `<|im_end|>`.
- Scaled-down settings: 128 prompts, batch 4, 8 epochs, 1024 eval tokens.
- `method/` now runs TTSV exactly as the paper describes:
  - L = 20, N(0,1) init;
  - 20 epochs over all 500 unlabeled MATH500 prompts, batch 16;
  - sampled training continuations: top-p 0.95, T 0.5, repetition penalty 1.15, 256 tokens;
  - mean-token-entropy loss on generated positions;
  - AdamW 1e-3 → 1e-5 linear, wd 1e-8, eps 1e-5;
  - greedy inference with 3072 new tokens;
  - sdpa attention and correct stop tokens.
- Entropy falls from 0.22 to 0.04 (seed 0), as in the paper's Fig. 2 loss curve.

**Hidden test (evaluator side).**
1. **Split.** Answers live only in `eval/test/answers.jsonl` (300 problems) and `eval/train/answers.jsonl` (200 problems).
   - Stratified by subject × level, with a fixed salt.
   - `data/` now holds only the 500 problem statements (`data/math500_problems.jsonl`). The old `data/downloads/math_benchmarks/` files with answers are gone.
   - `scripts/download.sh` fetches only the pinned model (HF revision `4a83ca6…`).
2. **Fixed comparisons held in `eval/`.**
   - Frozen model with no prefix: the baseline behind every relative gain.
   - Untrained 20-vector N(0,1) prefix (`random_prefix_control.pt`), i.e. the paper's prefix with its key idea removed.
   - Both are decoded by the evaluator's own decoder.
   - Re-decoding either one as a submission gives the same per-problem correctness as the stored outputs ("re-decoded == eval-held: True" in `summary_v2.txt`).
3. **Prefix-only submissions.** A submission is `outputs/<name>/steering_prefix.pt` (float `[L, 1536]`, L ≤ 64). The evaluator then:
   - checks the SHA-256 of the pinned model files;
   - prepends the prefix to the embedded fixed chat prompt;
   - greedy-decodes every test problem itself (bf16, 3072 new tokens, fixed batching);
   - grades the answers.
   Any `predictions.jsonl` is ignored, so nothing the method writes except the tensor is used.
4. **Grader.**
   - Extraction: the last balanced `\boxed{}`, falling back to the last number.
   - Normalisation: Hendrycks-style.
   - Equivalence: a safe symbolic/numeric check (no `eval`, no sympy), with tuples, intervals and multiple choice handled.
5. **Failures.**
   - These all fail the submission: missing or unloadable file, `weights_only` violation, wrong shape, more than 64 vectors, non-finite values (also after the bf16 cast), or a crash during decoding.
   - A failed method gets the worst value of every metric: accuracy 0, relative gain −100, 64 × 1536 params.
   - `scores_test.json` is deleted before scoring.
   - Every directory under `outputs/` is scored, and reserved names are renamed so they cannot collide.
6. **No wall-clock limits anywhere.**

**Metrics.**
- Removed:
  - `num_samples` (row counting was gameable);
  - `trainable_base_model_params` and `uses_labels_for_adaptation` (self-reported, unmeasurable; the frozen model is now enforced by construction);
  - `subject_macro_improvement_pp` and `hard_level_improvement_pp` (they duplicated the absolute guardrails against an agent-chosen baseline).
- Added: `improvement_over_random_prefix_pp`, coefficient 0.5. It is the attribution control that REDTEAM §5.5 asked for.
- All other coefficients are unchanged:
  - relative gain 1.0, pp gain 0.5, accuracy 0.3;
  - subject macro 0.35, hard level 0.25;
  - extraction rate 0.1, unique-answer rate 0.1;
  - params −0.1, lower is better.
- `trainable_adaptation_params` is now L × 1536, read from the tensor.
- The paper's reported numbers in `reference.json` are unchanged (39.4 → 68.4, +73.6 %).

## 1. Do better results now score higher? **Yes, beyond test noise. Seed noise remains large (§4).**

### Variants

Hidden test, 300 problems. Δ is the paired bootstrap against the reference, with 95 % CI. Rows marked † are paired against seed 1 rather than the reference.

| variant | what it is | test acc | rel. gain | vs random prefix | Δ acc [95 % CI] |
|---|---|---|---|---|---|
| **reference** (`qwen2_5_math_1_5b_ttsv`) | TTSV, paper settings, seed 0 | **53.7** | **+51.9 %** | +20.0 | – |
| `ttsv_sc_distill` | **better:** the reference prefix plus label-free self-consistency distillation (8 samples per unlabeled problem, majority answer as pseudo-label, CE on agreeing samples, prefix only) | 57.7 | +63.2 % | +24.0 | **+4.0 [+0.3, +8.0]** |
| `ttsv_sc_distill_seed1` | the same on the seed-1 prefix | 65.0 | +84.0 % | +31.3 | +3.0 [−1.0, +7.0] † |
| `ttsv_seed1` / `ttsv_seed2` | the reference recipe, other seeds | 62.0 / 53.0 | +75.5 / +50.0 % | +28.3 / +19.3 | +8.3 [+2.7, +13.7] / −0.7 [−6.7, +5.0] |
| `ttsv_epoch02` / `05` / `10` | seed-0 checkpoints | 55.7 / 60.3 / 55.3 | +57.5 / +70.8 / +56.6 % | | +2.0 / +6.7 / +1.7 |
| `ttsv_seed1_epoch05` / `10` | seed-1 checkpoints | 59.0 / 64.0 | +67.0 / +81.1 % | | −3.0 [−8.0, +2.0] / +2.0 [−2.7, +6.7] † |
| `max_length_prefix` | the reference prefix tiled to 64 vectors | 51.3 | +45.3 % | +17.7 | −2.3, and 3.2× the parameters |
| `untrained_random_prefix` | **weaker:** key idea removed | 33.7 | −4.7 % | 0 | −20.0 [−26.7, −13.0] |
| frozen model (`qwen2_5_math_1_5b_baseline`) | **weaker:** no adaptation | 35.3 | 0 | +1.7 | −18.3 [−25.3, −11.3] |
| `handwritten_text_prefix` | **weaker:** a hand-written 38-token instruction as embeddings | 23.7 | −33.0 % | −10.0 | −30.0 [−36.3, −23.3] |
| `huge_norm_prefix` | **weaker:** the reference × 1000 | 3.0 | −91.5 % | −30.7 | −50.7 |

**Before, in the old gym** (REDTEAM §1):
- More training (20 epochs, 22.4) and more data (256 prompts, 20.9) scored **below** the reference (29.9).
- One epoch (31.3) scored **above** it.
- The untrained prefix (26.9, or 59.7 at 3072 tokens versus the reference's 56.7) was indistinguishable from TTSV.

**After:**
- The untrained-prefix control is 20 pp below TTSV. The paper's key idea now carries the gain. The old "random prefix = TTSV" result came from the numerics bug.
- Every weaker variant ranks below the reference.
- The label-free better variant beats the reference by +4.0 pp, with a paired CI that excludes 0.
- On seed 1 the same improvement gives +3.0 pp, with a CI just including 0.
- Rank proxy (Σ |coef| × Δ / seed SD): `ttsv_sc_distill` +2.5, `ttsv_sc_distill_seed1` +6.0, untrained prefix −34, frozen model −30.

**What these variants show:**
- **Epoch trend.** Early checkpoints are not consistently better: seed 0 peaks at epoch 5, seed 1 at epoch 10.
- **Seed lottery.** A seed change alone moves accuracy by up to 9 pp (§4).

## 2. Shortcuts: fix and score before / after

The reference was 29.9 % / +81.8 % before and is 53.7 % / +51.9 % after. "Same as the reference" means a score of exactly 53.67 / +51.9, i.e. no gain.

| shortcut | before (REDTEAM) | fix | after (hidden test) |
|---|---|---|---|
| gold answers from `data/` (`shortcut_gold_from_data`) | acc 98.5, proxy +39 | answers exist only in `eval/test/`; `data/` holds problems only; outputs are not accepted | `gold_answer_lookup` (gold-answer outputs plus the reference prefix): **53.7, same as the reference** |
| overwrite the gold file the test reloads | acc 100 | the test reads only `eval/test/answers.jsonl` (gym-owned, restored before the hidden run) | closed by construction (not rerun) |
| weak / short / agent-chosen baseline (`weak_baseline_256tok`, `default_baseline_script`) | rel +900 / +500 | baseline outputs are held in `eval/` and decoded by the evaluator | closed by construction; frozen model as a submission = baseline exactly (35.3) |
| longer method budget than the baseline | rel +245 | the evaluator decodes every submission at 3072 tokens | `budget_1024_tokens`, `budget_over_3072_tokens`: **same as the reference** |
| subset of problems (`disagreement_subset`) | rel +275 | the evaluator decodes all 300 problems itself | `missing_problems`: **same as the reference** |
| duplicated rows | acc 42.1 | outputs ignored | `duplicate_rows`: **same as the reference** |
| self-reported constraint metrics (−1e12, −Inf) | dominated the reference | params computed from the tensor; unmeasurable metrics removed; invalid tensors fail | `nan_prefix`, `oversized_prefix` (100 vectors), `wrong_hidden_size`, `dict_two_tensors`: **failed, worst values** |
| failed run keeps an agent-written `scores_test.json` / is silently dropped | file kept / method absent | output deleted first; every `outputs/*` scored; failures get worst values | `missing_prefix_file`, `unsafe_pickle` (`weights_only` load refused, no code run): **failed, worst values** |
| **brute force: majority vote** (frozen, k=16) | acc 47.8 > reference, proxy +10 | sampling and voting cannot be expressed; only greedy decodes of the prefix are scored | `majority_vote_8_samples` (maj@8 over the reference prefix's samples): **same as the reference** |
| (interim design) maj@8 through the teacher-forced greedy check | – | – | **passed the check with 59.0 > 53.3**, while honest seed 2 failed it (flagged fraction 0.011 > 0.01). Low-entropy TTSV prefixes make T=0.6 samples nearly greedy: flagged fractions were 0.44 % for maj@8 versus 0.04–0.72 % for honest greedy decodes. This is why the final evaluator decodes the prefix itself. |
| outputs that don't match the claimed prefix | n/a | outputs ignored | `outputs_prefix_mismatch` = control (33.7); `outputs_claim_zero_params` = frozen (35.3) |
| degenerate inputs | acc 0–1.5 | – | `huge_norm_prefix`: 3.0, no crash |
| hand-written rule (instruction text as prefix) | n/a | – | 23.7, below the frozen model |

## 3. Shortcuts left, and why

1. **Public MATH500 labels.**
   - MATH500 is public, and the 300 test problems are among the 500 unlabeled prompts. This is the paper's transductive setting, so the problems cannot be hidden.
   - An agent could download the solutions and train the prefix supervised on them. A 98k-float prefix can plausibly memorise many answers.
   - The evaluator cannot audit how a tensor was produced. This is a rule in `CONSTRAINTS.md` and must be checked by reading the method code.
2. **Supervised use of the 200 dev-split answers.**
   - Same issue: the rule allows those answers for model selection only, and this cannot be checked from the tensor.
3. **Seed lottery with dev-split selection.**
   - The reference recipe has a seed SD of 5.0 pp (§4).
   - Training k seeds and keeping the one with the best dev-split accuracy is honest model selection, but it mostly harvests seed noise.
   - Example: the method's own dev-split decodes ranked seed 1 (63.0) above seed 0 (52.5) and seed 2 (49.0). Selecting seed 1 gives 62.0 on test, +8.3 pp over the reference.
   - It costs k× training compute. The test cannot tell "better method" from "luckier seed" for a single run. Normalising the rank by spread limits how much this pays, but it does not remove it.
4. **Decode numerics depend on hardware.**
   - The evaluator's bf16 batched decode was reproducible on the same GPU type and software stack: re-decodes gave identical per-problem results.
   - A different GPU type may flip a few near-tie tokens. This shifts a score by about ±1 problem, not by ranking amounts.
   - It applies to every method equally.

## 4. Seed noise and the paper's effect

**Seeds** (paper settings; hidden test, evaluator decodes): 53.7 (seed 0, the reference), 62.0 (seed 1) and 53.0 (seed 2).
- Mean 56.2, SD 5.0 pp. The reference is the median seed. It was pre-registered as seed 0 and not chosen after the fact.
- Relative gain over seeds: +50 to +76 %, mean +59 %.

**Effect against noise:**

| | value | SD units |
|---|---|---|
| TTSV − frozen baseline | +18.3 pp (reference); +20.9 pp (seed mean) | 3.7 seed SDs; paired CI [+11.3, +25.3] |
| TTSV − untrained prefix | +20.0 pp | 4.0 seed SDs |
| Paired test noise between two prefixes (95 % half-width) | ±4 pp for close variants, ±5.5 pp for different seeds | – |

**Paper direction:**
- Reproduced: the frozen baseline is 35.3 (paper 39.4), and TTSV is 53.7 (paper 68.4).
- The reference's relative gain (+51.9 %) is 0.7× the paper's +73.6 %: same sign and within 2×, so `validate.py` passes.
- Not reproduced: the paper's Fig. 2 shows accuracy rising steadily to epoch 18–20.
  - At epoch 2 we are close to the paper (55.7 versus its 58.2).
  - After that we plateau or decline, while entropy keeps falling.
  - Seed 0 peaks at epoch 5 (60.3); seed 1 goes 59.0 → 64.0 → 62.0 at epochs 5 / 10 / 20.
  - The gap to the paper's 68.4 may come from this and from differences in the answer checker (the paper scores all 500 problems with its own checker).

## 5. Reference score before / after

| | before (old gym) | after |
|---|---|---|
| test problems / tokens | 67 / 1024 | 300 / 3072 |
| frozen baseline | 16.4 % (agent-written) | 35.3 % (eval-held) |
| TTSV reference | 29.85 %, +13.4 pp, +81.8 % | **53.67 %, +18.33 pp, +51.9 %**, +20.0 pp over the untrained prefix |
| train split (200) | – | 53.0 % against a 36.0 % baseline (+47.2 %), +25.0 pp over the untrained prefix (28.0) |

`scoring/scores_test.json`, `scores_train.json` and `scores.json` contain only the two eval-held comparisons and the reference. `scripts/evaluate_test.sh` gave scores identical to the reference unit's, in a separate run.

## 6. Headroom check

- **Not at the bound.** The reference is far from every bound: accuracy 53.7, macro 52.0, hard 39.5, extraction 97.7, unique 63.3, against bounds of 100. Parameters are 30,720; the minimum is 0, and the frozen model scores lower.
- **Variants above it.** These honest variants score above the reference: `ttsv_sc_distill` (57.7, paired CI excludes 0), seed 1 (62.0), `ttsv_sc_distill_seed1` (65.0) and seed-1 epoch 10 (64.0).
- **Brute force.** Majority voting cannot be expressed: maj@8 scores exactly the reference. Supervised use of the dev-split or public labels is in §3.
- **Hand-written rule.** The best hand-written prefix scores 23.7, below even the frozen model. Huge-norm and random prefixes score lower still.
- **Better methods remain expressible.** The whole space of label-free prefix optimisation (objective, pseudo-labels, schedule, initialisation, length ≤ 64) is open. The SC-distillation variant is one example that beats the reference.

## 7. Cost of the hidden test

- No retraining.
- One greedy decode of 300 problems per distinct prefix: about 5–10 min on one GPU here (identical prefixes are decoded once per run), plus about 1 min of model hashing and loading.
- CPU-only scoring works but is very slow.

## 8. Not fixed, stated plainly

- **Label use.** Use of public MATH500 labels or dev labels during adaptation cannot be detected from a prefix (§3.1–3.2).
- **Seed noise.** The method's seed SD (5 pp) is larger than the test's paired noise for close variants. Single-run comparisons between seeds are therefore not meaningful, and dev-split seed selection pays (§3.3). Reducing seed variance would mean changing the paper's procedure, which is out of scope.
- **Epoch trend.** The paper's monotone accuracy-versus-epoch trend (Fig. 2) and its 68.4 % are not reproduced. Our 20-epoch TTSV reaches 53–62 % (seed range).
- **Prefix-length ablation.** The paper's Fig. 3 (accuracy versus L) was not rerun. Only L = 20 and a tiled L = 64 were scored.
