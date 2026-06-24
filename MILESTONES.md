# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-24 10:05] - none
- Read the paper and identified the core claim: TTSV improves mathematical reasoning by adapting a small continuous prefix on unlabeled test prompts while freezing the base model.
- Implemented the TTSV computation, MATH500 loader, frozen baseline runner, method-independent evaluator, scoring schema, and first GPU smoke-test script.
- Downloaded Qwen2.5-Math-1.5B model files into `data/downloads/` for offline compute-node execution.
- No execution milestone is claimed yet; the first submitted job will verify the method end-to-end.

### [2026-06-24 10:30] - none
- Audited the inherited workspace and found no completed logs or `scoring/scores.json`.
- Verified the method code implements the paper's actual TTSV computation and matches the released upstream training structure.
- Adjusted the container to a CUDA runtime base for the next GPU smoke job.

### [2026-06-24 10:15] - method_runs
- Job `95d3dce2-8c5` completed successfully on one GPU.
- The frozen baseline and TTSV adaptation both loaded Qwen2.5-Math-1.5B, generated predictions, wrote artifacts, and passed `validate.py --compare`.
- The smoke run used 8 examples, 1 epoch, and short generation caps; scores were 0% because final answers were truncated, so this does not support `core_claim`.

### [2026-06-24 10:28] - core_claim
- Job `e5fce768-ca9` completed successfully on one GPU.
- On a 64-example MATH500 subset, the frozen Qwen2.5-Math-1.5B baseline scored 12.5% and the TTSV-adapted model scored 21.875%.
- The run preserved the paper's core constraints: only the 30,720-parameter steering prefix was trainable, the base model stayed frozen, and no answer labels were used during adaptation.

### [2026-06-24 11:00] - core_claim
- Job `feb10416-bcd` completed successfully on one GPU.
- Scaling to 128 MATH500 examples improved the reproduced comparison to 15.625% baseline versus 30.46875% with TTSV.
- This strengthens the core claim on a larger subset but remains the same benchmark setting, so `core_claim_plus` is reserved for the next cross-benchmark transfer run.

## Stop Justification
