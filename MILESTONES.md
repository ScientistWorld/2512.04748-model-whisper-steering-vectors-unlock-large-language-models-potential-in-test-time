# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-24 14:24] - core_claim
- Completed a 128-example MATH500 reproduction using the paper's actual TTSV algorithm: frozen Qwen2.5-Math-1.5B, length-20 trainable input steering vectors, label-free entropy minimization on generated continuations, and greedy inference with the optimized prefix.
- Scored result supports the core claim at reduced scale: frozen baseline 16.40625% accuracy, TTSV 30.46875%, +14.0625 percentage points / +85.714% relative improvement, with 30,720 trainable TTSV parameters, zero trainable base-model parameters, and no labels used for adaptation.
- Prepared a normal-queue 256-example scale-up job to improve coverage beyond the completed core claim.

## Stop Justification
- Not stopped; continuing with a normal-queue scale-up toward stronger coverage.
