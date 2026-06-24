# Progress

## What Works

- Paper analysis is complete for the core Qwen2.5-Math-1.5B/MATH500 result.
- The workspace now contains a real TTSV implementation: a frozen causal LM with a trainable length-20 embedding prefix, entropy-minimization adaptation on sampled unlabeled continuations, and greedy inference with the optimized prefix.
- MATH500 and AMC23 test files are tracked under `data/math_benchmarks/`.
- Qwen2.5-Math-1.5B has been downloaded under `data/downloads/models/Qwen2.5-Math-1.5B` for offline compute-node loading.
- The evaluator reads prediction artifacts and writes `scoring/scores.json`; it does not import from `method/`.
- Continuation audit confirmed the implementation follows the paper and upstream training code rather than a surrogate: frozen base model, prefix embeddings, sampled training generations, entropy loss over non-padding generated tokens, and greedy evaluation are all present.

## Results

- No reproduced numbers yet. The first submitted GPU test job will run an 8-example smoke test for the frozen baseline and TTSV.
- Paper reference target from Table 2: Qwen2.5-Math-1.5B on MATH500 improves from 39.4% baseline accuracy to 68.4% with TTSV.

## Remaining

- Run the smoke job to confirm model loading, TTSV adaptation, greedy inference, evaluation, and validation.
- If the smoke job succeeds, scale to the full 500-example MATH500 setting with the paper's 20 adaptation epochs.
- Add AMC23 or another reported setting after the MATH500 core claim is established.

## Issues

- No completed job artifacts were present when continuation began. Numerical reproduction has not yet been tested on compute.
- The container base was switched from CPU-only `python:3.11-slim` to CUDA runtime because the reproduction requires GPU model loading and generation.

## Deviations from Paper

- First smoke job intentionally scales resources, not procedure: 8 MATH500 examples, 1 adaptation epoch, shorter generation limits. This is only to validate the pipeline and will not be used to claim `core_claim`.
- Planned full core run uses the paper's Qwen2.5-Math-1.5B model, MATH500 dataset, length-20 TTSV, frozen base model, unlabeled entropy adaptation, and greedy decoding.
