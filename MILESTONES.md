# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-24 16:27] - core_claim
- Verified the existing implementation is the paper's TTSV algorithm: a length-20 trainable embedding prefix is prepended to prompts, the base model is frozen, and the prefix is optimized by generated-token entropy minimization on unlabeled test prompts.
- Restored the compact MATH500 core-claim result in `scoring/scores.json`: baseline 12.5% accuracy versus TTSV 25.0% accuracy on 64 examples.
- Constraint metrics are satisfied: 30,720 TTSV parameters, zero trainable base-model parameters, and zero labels used during adaptation.
- `python validate.py --compare` passes with method-independent evaluation reading prediction artifacts.

## Stop Justification
- Completed at milestone `core_claim`. Higher milestones would require longer runs toward the full 500-example, 20-epoch paper setting and additional benchmark coverage.
