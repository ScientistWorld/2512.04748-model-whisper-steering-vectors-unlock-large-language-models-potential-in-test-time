# Progress

## What Works

- Paper analysis is complete for the core Qwen2.5-Math-1.5B/MATH500 result.
- The workspace now contains a real TTSV implementation: a frozen causal LM with a trainable length-20 embedding prefix, entropy-minimization adaptation on sampled unlabeled continuations, and greedy inference with the optimized prefix.
- MATH500 and AMC23 test files are tracked under `data/math_benchmarks/`.
- Qwen2.5-Math-1.5B has been downloaded under `data/downloads/models/Qwen2.5-Math-1.5B` for offline compute-node loading.
- The evaluator reads prediction artifacts and writes `scoring/scores.json`; it does not import from `method/`.
- Continuation audit confirmed the implementation follows the paper and upstream training code rather than a surrogate: frozen base model, prefix embeddings, sampled training generations, entropy loss over non-padding generated tokens, and greedy evaluation are all present.
- A 64-example MATH500 run demonstrates the core claim directionally: TTSV improves the frozen model while preserving the frozen-base/no-label constraints.

## Results

- Smoke job `95d3dce2-8c5` completed successfully:
  - baseline: 0.0% on 8 MATH500 examples
  - TTSV: 0.0% on 8 MATH500 examples
  - TTSV trainable parameters: 30,720
  - trainable base-model parameters: 0
  - labels used for adaptation: 0
- The 0.0% smoke score is not treated as a reproduction result because `TTSV_EVAL_MAX_NEW_TOKENS=128` cut off final answers before boxed outputs on the inspected samples.
- Medium job `e5fce768-ca9` completed successfully:
  - baseline: 12.5% on 64 MATH500 examples
  - TTSV: 21.875% on 64 MATH500 examples
  - absolute improvement: +9.375 percentage points
  - TTSV trainable parameters: 30,720
  - trainable base-model parameters: 0
  - labels used for adaptation: 0
- Expansion job `feb10416-bcd` completed successfully:
  - baseline: 15.625% on 128 MATH500 examples
  - TTSV: 30.46875% on 128 MATH500 examples
  - absolute improvement: +14.84375 percentage points
  - TTSV trainable parameters: 30,720
  - trainable base-model parameters: 0
  - labels used for adaptation: 0
- Paper reference target from Table 2: Qwen2.5-Math-1.5B on MATH500 improves from 39.4% baseline accuracy to 68.4% with TTSV.

## Remaining

- Run an AMC23 transfer job using the MATH500-trained prefix without re-optimization, alongside an AMC23 frozen baseline.
- If transfer succeeds and time remains, scale toward the full 500-example MATH500 setting with the paper's 20 adaptation epochs.

## Issues

- Smoke execution worked, but the generation cap was too low for scoring. The next run increases evaluation generation length.
- Qwen emitted a sliding-window attention warning under SDPA, so model loading now uses eager attention.
- The 128-example run still uses a shorter 1024-token evaluation cap than the paper's 3072-token cap to fit the current budget.

## Deviations from Paper

- First smoke job intentionally scales resources, not procedure: 8 MATH500 examples, 1 adaptation epoch, shorter generation limits. This is only to validate the pipeline and will not be used to claim `core_claim`.
- The first core-claim run used 64 MATH500 examples, 5 adaptation epochs, 128 training-generation tokens, and 512 evaluation tokens. It preserves the paper's algorithm but is smaller than the reported Table 2 setting.
- The expanded core run used 128 MATH500 examples, 8 adaptation epochs, 256 training-generation tokens, and 1024 evaluation tokens. It preserves the paper's algorithm but is smaller than the reported Table 2 setting.
- The next transfer run applies the MATH500-trained prefix to AMC23 without AMC23 label use or AMC23-specific re-optimization; this tests a separate benchmark setting while keeping the same artifact.
