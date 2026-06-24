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

## Next Step
- Stop at `core_claim_plus`. The 160-example attempt was cancelled because progress at 20 minutes made completion before the one-hour scheduler timeout unlikely.

## Stop Justification
- Completed at milestone `core_claim_plus`.
