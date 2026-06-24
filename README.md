# Overview

This paper studies lightweight test-time adaptation for LLM mathematical reasoning. Instead of updating model weights, it optimizes a small continuous prefix in embedding space on unlabeled test prompts by minimizing output entropy.

The packaged reproduction targets the paper's Qwen2.5-Math-1.5B MATH500 result. It provides a frozen baseline, the TTSV adaptation loop, and a method-independent evaluator that scores accuracy plus constraints proving the base model stayed frozen and no labels were used for adaptation.

---

# Problem

Given an unlabeled set of mathematical reasoning prompts and a fixed pretrained causal language model, improve answer accuracy at test time without using gold answers and without changing the model's internal weights.

The benchmark task in this environment is MATH500-style problem solving. A system receives a problem statement and must generate a chain-of-thought style response whose final answer is recoverable from a `\boxed{...}` expression or final numeric answer.

Any future method must produce prediction artifacts in the same JSONL format consumed by `scripts/evaluate.sh`.

---

# Method

The paper proposes Test-Time Steering Vectors (TTSV). TTSV is a short trainable tensor in the model embedding space, prepended to every input embedding sequence while the causal LM's parameters remain frozen.

During adaptation, the current TTSV is used to sample continuations for unlabeled test prompts. The prompt and sampled continuation are then forwarded through the frozen model with TTSV prepended, and only the TTSV tensor is updated to minimize average token entropy over generated response positions. The paper uses length `L=20`, AdamW, a Qwen learning rate of `1e-3` decayed toward `1e-5`, weight decay `1e-8`, epsilon `1e-5`, sampled training generation with top-p `0.95`, temperature `0.5`, and repetition penalty `1.15`.

At inference time, the optimized TTSV is fixed and prepended to all prompts; decoding is greedy. This environment implements that computation in `method/ttsv.py` and `method/run_ttsv.py`.

---

# Evaluation

Evaluation reads method output artifacts, not method code. Each prediction JSONL row must include `prediction_text` and `gold`; optional metadata includes response entropy and method name.

The primary benefit metric is exact-answer accuracy after extracting the final boxed answer or final number from the model output. Constraint metrics check that test-time adaptation remains lightweight and label-free: trainable base-model parameters must remain zero, and gold labels must not be used during adaptation.

The main comparison is Qwen2.5-Math-1.5B on MATH500, matching the paper's Table 2. The reusable evaluator is `scripts/evaluate.sh`, which writes `scoring/scores.json`.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 15m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

<!-- Write your progress here -->

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 44m | **GPU**: 2.6h
- **Jobs**: 7 total (4 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

### [2026-06-24 11:46] - core_claim
- Job `9ad5f9da-c0d` generated MATH500 and AMC23 transfer predictions, but exited nonzero because `reference.json` did not yet include the new AMC23 transfer experiment.
- The transfer result was negative at 1.5B scale: 15.0% AMC23 baseline versus 7.5% with the MATH500-trained prefix.
- Milestone remains `core_claim`; the next job tests AMC23-specific TTSV adaptation with the same paper algorithm.

### [2026-06-24 12:08] - core_claim
- Job `4f723216-a0b` completed successfully and validation passed with all three scored experiments.
- AMC23-specific adaptation was negative at this reduced scale: 15.0% frozen baseline versus 5.0% with an AMC23-optimized TTSV prefix.
- Milestone remains `core_claim`; the next job scales the central MATH500 experiment to 256 examples.

### [2026-06-24 13:12] - core_claim
- Job `76eb7698-f9c` was killed by the one-hour scheduler timeout.
- Training was healthy and reached epoch 8 step 47/64 on the 256-example MATH500 run, but inference and scoring did not complete.
- Milestone remains `core_claim`; the next job uses 192 examples and 5 epochs to complete within the observed time limit.

### [2026-06-24 14:15] - core_claim
- Job `f788864d-542` was cancelled at the 60-minute progress check.
- The retry was healthy after a worker restart but had only reached epoch 3 step 34/48 on the 192-example MATH500 setting, so it was unlikely to finish inference and scoring within the test-node time limit.
- The packaged default now uses the completed 128-example, 8-epoch MATH500 configuration; milestone remains `core_claim`.

</details>


---

# Reproduction Milestones

**Current: method_runs**

## Stop Justification
- Completed at milestone `method_runs`.
