# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-24 16:27] - core_claim
- Verified the existing implementation is the paper's TTSV algorithm: a length-20 trainable embedding prefix is prepended to prompts, the base model is frozen, and the prefix is optimized by generated-token entropy minimization on unlabeled test prompts.
- Restored the compact MATH500 core-claim result in `scoring/scores.json`: baseline 12.5% accuracy versus TTSV 25.0% accuracy on 64 examples.
- Constraint metrics are satisfied: 30,720 TTSV parameters, zero trainable base-model parameters, and zero labels used during adaptation.
- `python validate.py --compare` passes with method-independent evaluation reading prediction artifacts.

### [2026-06-24 16:35] - core_claim
- Continuation audit found that the evaluator trusted a `gold` field in method artifacts; fixed it so scoring reloads answers from benchmark files using `(dataset, idx)` and ignores method-supplied labels.
- Removed gold labels from newly generated method artifacts and updated evaluation documentation accordingly.
- Standalone `scripts/evaluate.sh` still reproduces the compact core result after the fix: baseline 12.5% versus TTSV 25.0% on 64 MATH500 examples.
- Prepared a 128-example, 8-epoch MATH500 scale-up job to try to push beyond the compact core claim.

### [2026-06-24 17:16] - core_claim_plus
- Completed the 128-example, 8-epoch MATH500 scale-up.
- Current scored artifact: baseline 16.40625% accuracy versus TTSV 30.46875% accuracy on 128 examples.
- Absolute improvement is +14.0625 percentage points and relative improvement is +85.71428571428571%, while preserving 30,720 TTSV parameters, zero trainable base-model parameters, and zero labels used for adaptation.
- `python validate.py --compare` passes with the larger scored artifact.

### [2026-06-24 18:15] - core_claim_plus
- Hardened the reusable run and evaluation path without changing the scored artifact.
- `scripts/run.sh` now regenerates baseline and TTSV outputs before scoring, and `scripts/reproduce.sh` delegates to that full local reproduction path.
- Evaluators now load references only from benchmark files and canonical scoring rejects mismatched baseline/candidate example keys.
- `python validate.py --compare` passes after these packaging fixes.

### [2026-06-24 18:19] - core_claim_plus
- Final verification preserved the `core_claim_plus` milestone.
- Confirmed download URLs return HTTP 200, committed code has no `shared/` paths, and `eval/`/`data/` do not import from `method/`.
- Reworded gym-facing scoring documents to remove method-specific details and made `scripts/evaluate.sh` accept a generic candidate prediction artifact.
- `bash scripts/evaluate.sh`, both split evaluators, and `python validate.py --compare` pass.

### [2026-06-24 18:24] - core_claim_plus
- Independent audit confirmed the method implementation matches TTSV: frozen base model, length-20 embedding prefix, entropy minimization on generated continuations, and greedy inference with the optimized prefix.
- Hardened canonical scoring so `scoring/scores.json` now includes all declared guardrail metrics: subject macro accuracy, hard-level accuracy, answer extraction rate, and unique answer rate.
- Updated `scoring/TARGETS.md` to require those guardrail metrics alongside the primary benefit and frozen-base/no-label constraint metrics.
- `bash scripts/evaluate.sh`, `bash scripts/evaluate_train.sh`, `bash scripts/evaluate_test.sh`, and `python validate.py --compare` pass.

### [2026-06-24 18:31] - core_claim_plus
- Final verification preserved the `core_claim_plus` milestone.
- Renamed the scored compact-adaptation constraint from the implementation-specific key to `trainable_adaptation_params` across reference, scores, and gym-facing docs.
- Verified all URLs in `scripts/download.sh` return HTTP 200 and confirmed there are no committed `shared/` path references.
- `bash scripts/evaluate.sh`, `bash scripts/evaluate_train.sh`, `bash scripts/evaluate_test.sh`, and `python validate.py --compare` pass after the scoring schema cleanup.

### [2026-12-12] - core_claim_plus (hardening iteration)
- Rebuilt the reproduction at the paper's settings (L=20, N(0,1), 20 epochs x 500 unlabeled MATH500 prompts, batch 16,
  entropy minimisation on sampled 256-token continuations, AdamW 1e-3 -> 1e-5, greedy 3072-token inference) after fixing two
  decoding-numerics bugs (eager bf16 attention, no stop at <|im_end|>).
- Hidden test rebuilt: 300 held-out problems with answers only in eval/test/; submissions are the prefix tensor only and the
  evaluator greedy-decodes them itself; eval-held frozen baseline and untrained-random-prefix control; failures get worst values.
- Hidden test: frozen 35.3 % -> TTSV 53.7 % (+18.3 pp, +51.9 % relative; paper 39.4 -> 68.4, +73.6 %), +20.0 pp over the
  untrained random prefix (33.7 %). Seeds 0/1/2: 53.7 / 62.0 / 53.0. Train split: 36.0 -> 53.0 %.
- Not reproduced: the paper's monotone accuracy rise over epochs (Fig. 2); prefix-length ablation (Fig. 3) not run.
- Details: HARDENING.md.

## Next Step
- Stop at `core_claim_plus` (hardening iteration complete; see HARDENING.md).

## Stop Justification
- Completed at milestone `core_claim_plus`.
