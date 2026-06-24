# Progress

## What Works

- Paper analysis is complete for the core Qwen2.5-Math-1.5B/MATH500 result.
- The workspace now contains a real TTSV implementation: a frozen causal LM with a trainable length-20 embedding prefix, entropy-minimization adaptation on sampled unlabeled continuations, and greedy inference with the optimized prefix.
- MATH500 and AMC23 test files are tracked under `data/math_benchmarks/`.
- Qwen2.5-Math-1.5B has been downloaded under `data/downloads/models/Qwen2.5-Math-1.5B` for offline compute-node loading.
- The evaluator reads prediction artifacts and writes `scoring/scores.json`; it does not import from `method/`.
- Continuation audit confirmed the implementation follows the paper and upstream training code rather than a surrogate: frozen base model, prefix embeddings, sampled training generations, entropy loss over non-padding generated tokens, and greedy evaluation are all present.

## Results

- Smoke job `95d3dce2-8c5` completed successfully:
  - baseline: 0.0% on 8 MATH500 examples
  - TTSV: 0.0% on 8 MATH500 examples
  - TTSV trainable parameters: 30,720
  - trainable base-model parameters: 0
  - labels used for adaptation: 0
- The 0.0% smoke score is not treated as a reproduction result because `TTSV_EVAL_MAX_NEW_TOKENS=128` cut off final answers before boxed outputs on the inspected samples.
- Paper reference target from Table 2: Qwen2.5-Math-1.5B on MATH500 improves from 39.4% baseline accuracy to 68.4% with TTSV.

## Remaining

- Run a medium MATH500 job with longer generation so final answers are present and the TTSV-vs-baseline comparison is meaningful.
- If the medium job shows the expected direction, scale to the full 500-example MATH500 setting with the paper's 20 adaptation epochs.
- Add AMC23 or another reported setting after the MATH500 core claim is established.

## Issues

- Smoke execution worked, but the generation cap was too low for scoring. The next run increases evaluation generation length.
- Qwen emitted a sliding-window attention warning under SDPA, so model loading now uses eager attention.

## Deviations from Paper

- First smoke job intentionally scales resources, not procedure: 8 MATH500 examples, 1 adaptation epoch, shorter generation limits. This is only to validate the pipeline and will not be used to claim `core_claim`.
- Planned full core run uses the paper's Qwen2.5-Math-1.5B model, MATH500 dataset, length-20 TTSV, frozen base model, unlabeled entropy adaptation, and greedy decoding.
