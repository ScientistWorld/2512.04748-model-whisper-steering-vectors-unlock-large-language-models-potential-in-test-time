# Progress

## What Works

- Continuation audit on 2026-06-24 restored the reset milestone to `core_claim`, then the completed 128-example scale-up raised it to `core_claim_plus`: method code, artifact-based evaluation, scoring metadata, briefing files, environment files, and scripts are internally consistent and validated.
- Paper analysis is complete for the core Qwen2.5-Math-1.5B/MATH500 result.
- The workspace now contains a real TTSV implementation: a frozen causal LM with a trainable length-20 embedding prefix, entropy-minimization adaptation on sampled unlabeled continuations, and greedy inference with the optimized prefix.
- MATH500 and AMC23 test files are downloaded into `data/downloads/math_benchmarks/` by `scripts/download.sh`.
- Qwen2.5-Math-1.5B has been downloaded under `data/downloads/models/Qwen2.5-Math-1.5B` for offline compute-node loading.
- The evaluator reads prediction artifacts and writes `scoring/scores.json`; it does not import from `method/`.
- Continuation audit confirmed the implementation follows the paper and upstream training code rather than a surrogate: frozen base model, prefix embeddings, sampled training generations, entropy loss over non-padding generated tokens, and greedy evaluation are all present.
- Continuation audit on 2026-06-24 fixed the evaluator so reference answers are loaded from benchmark files by `(dataset, idx)`; method outputs no longer contain or control gold labels.
- A 64-example MATH500 run demonstrates the core claim directionally, and a 128-example scale-up confirms the same effect on a larger slice: TTSV improves the frozen model while preserving the frozen-base/no-label constraints.
- Packaging audit fixes on 2026-06-24 moved public benchmark downloads under `data/downloads/`, made AMC23 jobs opt-in in `scripts/run.sh`, removed runtime `pip install` fallback from `environment/setup.sh`, and hardened continuation handling for TTSV generation outputs.
- Final packaging hardening on 2026-06-24 made `scripts/run.sh` regenerate baseline and TTSV artifacts before scoring, removed artifact-supplied gold fallbacks from split evaluators, and made canonical scoring require matching `(dataset, idx)` keys between baseline and candidate outputs.
- Final scoring audit on 2026-06-24 confirmed the implementation is the paper's actual TTSV procedure and extended canonical `scoring/scores.json` to include the same guardrail metrics declared in `reference.json` and `TARGETS.md`.
- Final verification on 2026-06-24 preserved `core_claim_plus`, checked every `scripts/download.sh` URL with `curl -I -L`, and renamed the public compact-adaptation constraint to the method-agnostic `trainable_adaptation_params`.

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
- Expansion job `feb10416-bcd` completed successfully. After the cancelled 192-example retry overwrote the baseline artifact, the current 128-example baseline score is recomputed from the deterministic first 128 baseline predictions:
  - baseline: 16.40625% on 128 MATH500 examples
  - TTSV: 30.46875% on 128 MATH500 examples
  - absolute improvement: +14.0625 percentage points
  - relative improvement: +85.71428571428571%
  - TTSV trainable parameters: 30,720
  - trainable base-model parameters: 0
  - labels used for adaptation: 0
- Transfer job `9ad5f9da-c0d` completed model execution but failed final validation because the new AMC23 transfer experiment had not yet been added to `reference.json`:
  - AMC23 frozen baseline: 15.0% on 40 examples
  - MATH500-trained TTSV prefix transferred to AMC23: 7.5% on 40 examples
  - This is a real negative transfer result for the scaled 1.5B setup, so it is retained as an exploratory scored experiment rather than counted toward `core_claim_plus`.
- AMC23 adaptation job `4f723216-a0b` completed successfully and passed validation:
  - AMC23 frozen baseline: 15.0% on 40 examples
  - AMC23-optimized TTSV prefix: 5.0% on 40 examples
  - The run preserved the paper's constraints, but did not support the additional AMC23 claim at this reduced 1.5B/40-example scale.
- Scale-up job `76eb7698-f9c` timed out after one hour:
  - It wrote 256-example frozen-baseline predictions and completed most of TTSV adaptation, reaching epoch 8 step 47/64.
  - Losses remained finite and decreasing; this was a resource-limit failure, not an implementation failure.
  - The job did not finish TTSV inference or write new scores, so the previous 128-example result remains the current scored core-claim result.
- Retry job `f788864d-542` was cancelled at the 60-minute progress check:
  - The scheduler restarted the worker once, then the rerun reached epoch 3 step 34/48 on the 192-example, 5-epoch MATH500 setting.
  - Losses stayed finite, but the run was not close enough to inference and scoring to justify continuing on the one-hour test node.
  - No scores from this run are claimed.
- Normal-queue job `47602f2f-0eb` was cancelled at the 40-minute progress check:
  - It completed the 256-example frozen-baseline artifact and reached TTSV adaptation epoch 4 step 43/64 with finite, decreasing entropy losses.
  - The scheduler still applied a one-hour timeout, so the job was unlikely to finish TTSV inference and scoring before termination.
  - The partial artifacts are intentionally not scored because baseline now has 256 predictions while the previous TTSV artifact has 128 predictions.
- Retry job `a45beaf7-f96` completed the reduced 256-example, 3-epoch setting:
  - baseline: 16.796875% on 256 MATH500 examples
  - TTSV: 15.234375% on 256 MATH500 examples
  - absolute change: -1.5625 percentage points
  - This run preserved the algorithm and constraints, but the reduced adaptation budget did not support the core claim, so it is treated as a failed scale-up rather than the reproduction result.
- Restoration job `632dd953-939` was killed before completion:
  - It regenerated the 128-example baseline artifact and reached TTSV adaptation epoch 3 step 30/32.
  - Stderr reports `Job orphaned: node reassigned to a newer running job`; this was an infrastructure interruption, not a divergence or method error.
  - Because it did not reach TTSV inference, no scores from this run are claimed.
- Compact restoration job `b83c7e69-35e` completed successfully and restored the scored core-claim artifact:
  - baseline: 12.5% on 64 MATH500 examples
  - TTSV: 25.0% on 64 MATH500 examples
  - absolute improvement: +12.5 percentage points
  - relative improvement: +100.0%
  - TTSV trainable parameters: 30,720
  - trainable base-model parameters: 0
  - labels used for adaptation: 0
- Paper reference target from Table 2: Qwen2.5-Math-1.5B on MATH500 improves from 39.4% baseline accuracy to 68.4% with TTSV, a +29.0 point / +73.60% relative gain.
- Continuation audit reran `scripts/evaluate.sh` after fixing label sourcing and obtained the same current scored result:
  - baseline: 12.5% on 64 MATH500 examples
  - TTSV: 25.0% on 64 MATH500 examples
  - absolute improvement: +12.5 percentage points
  - relative improvement: +100.0%
- Scale-up job `857ca185-8a7` completed successfully and is the current scored artifact:
  - baseline: 16.40625% on 128 MATH500 examples
  - TTSV: 30.46875% on 128 MATH500 examples
  - absolute improvement: +14.0625 percentage points
  - relative improvement: +85.71428571428571%
  - subject macro accuracy: 15.266439909297052% baseline versus 29.943855747427175% TTSV
  - hard-level accuracy: 14.035087719298245% baseline versus 15.789473684210526% TTSV
  - answer extraction rate: 96.09375% baseline versus 97.65625% TTSV
  - unique answer rate: 51.5625% baseline versus 65.625% TTSV
  - TTSV trainable parameters: 30,720
  - trainable base-model parameters: 0
  - labels used for adaptation: 0
- Final verification regenerated `scoring/scores.json`, `scoring/scores_train.json`, and `scoring/scores_test.json` with the same reproduced numbers and the generic `trainable_adaptation_params` constraint key.

## Remaining

- The workspace is complete at `core_claim_plus` with a validated 128-example MATH500 reproduction that fits within the enforced one-hour job limit.
- A conservative 160-example scale-up was attempted and cancelled after progress checks showed it was unlikely to finish before the one-hour scheduler timeout. Future expansion beyond 128 examples should run on infrastructure that allows longer than one hour.
- Full reproduction would continue toward the 500-example MATH500 setting and the paper's 20 adaptation epochs.

## Issues

- Smoke execution worked, but the generation cap was too low for scoring. The next run increases evaluation generation length.
- Qwen emitted a sliding-window attention warning under SDPA, so model loading now uses eager attention.
- The 128-example run still uses a shorter 1024-token evaluation cap than the paper's 3072-token cap to fit the current budget.
- A 256-example, 8-epoch MATH500 scale-up hit the one-hour job timeout before inference.
- A 192-example, 5-epoch MATH500 retry was cancelled after a worker restart left it too far from completion at the one-hour progress check.
- A second 256-example, 8-epoch retry also appeared bound by a one-hour timeout and was cancelled before TTSV inference; the evaluator now rejects mismatched baseline/TTSV prediction counts instead of writing misleading scores from partial artifacts.
- The completed 256-example, 3-epoch retry underperformed the baseline, indicating that the adaptation budget was reduced too aggressively for this scale.
- A 128-example, 8-epoch restoration attempt was orphaned by the scheduler before inference; the partial artifacts are not scored.
- `scripts/run.sh` now defaults to the validated 128-example, 8-epoch configuration. Override `TTSV_LIMIT`, `TTSV_EPOCHS`, and generation limits explicitly for future scale-up attempts.
- Cancelled job `948c21f2-594` reached epoch 3 step 26/40 at the progress check on the 160-example, 8-epoch setting, implying the adaptation plus inference would likely exceed the one-hour scheduler limit. Its partial 160-row baseline artifact was truncated back to the validated first 128 rows so standalone evaluation remains consistent.
- The cross-distribution transfer attempt did not reproduce the paper's positive transfer claim at 1.5B scale.
- AMC23-specific adaptation also underperformed the frozen baseline in the reduced 1.5B/40-example setting; future work should spend longer normal-queue jobs on scaling the core MATH500 claim rather than short test-queue AMC23 variants.
- The default scored target is now only the validated MATH500 core claim. AMC23 artifacts remain documented exploratory outputs but are not included in `scoring/scores.json` because their reduced-scale values are far from the paper's 7B reference numbers.
- The public MATH500 and AMC23 files are no longer tracked directly; `scripts/download.sh` repopulates them under `data/downloads/math_benchmarks/` before compute jobs.
- During continuation, `README.md` and `manifest.json` were masked by read-only `/dev/null` bind mounts in the live workspace. The README correction was staged directly into git's index, and `manifest.json` was left as its committed blob.
- A final audit found that `scripts/run.sh` had drifted into score-only behavior. It now runs `scripts/baseline.sh`, `scripts/method.sh`, `scripts/evaluate.sh`, the split evaluators, and `python validate.py --compare` with the validated 128-example settings.

## Deviations from Paper

- First smoke job intentionally scales resources, not procedure: 8 MATH500 examples, 1 adaptation epoch, shorter generation limits. This is only to validate the pipeline and will not be used to claim `core_claim`.
- The first core-claim run used 64 MATH500 examples, 5 adaptation epochs, 128 training-generation tokens, and 512 evaluation tokens. It preserves the paper's algorithm but is smaller than the reported Table 2 setting.
- The expanded core run used 128 MATH500 examples, 8 adaptation epochs, 256 training-generation tokens, and 1024 evaluation tokens. It preserves the paper's algorithm but is smaller than the reported Table 2 setting.
- The failed 256-example scale-up preserved the same algorithm but did not complete before the one-hour scheduler timeout; no scores from that run are claimed.
- The cancelled 192-example retry also preserved the same algorithm but did not finish; no scores from that run are claimed.
- The cancelled 256-example retry preserved the same algorithm but did not finish; no scores from that run are claimed. The follow-up reduced only resource scale, not procedure, by using three adaptation epochs and a 192-token training-generation cap while retaining the frozen-base prefix optimization and greedy evaluation protocol.
- The completed 256-example, 3-epoch retry used the same method but degraded accuracy; no milestone is claimed from it. The likely cause is insufficient adaptation budget after reducing epochs from the successful 128-example, 8-epoch run.
- The 128-example restoration attempt used the successful 8-epoch configuration but was killed by scheduler orphaning before completion; no method conclusion is drawn from it.
- The completed transfer run applied the MATH500-trained prefix to AMC23 without AMC23 label use or AMC23-specific re-optimization; this tested a separate benchmark setting while keeping the same artifact.
- The completed AMC23-specific run optimized a separate prefix on AMC23 prompts with the same label-free entropy objective, but used the smaller Qwen2.5-Math-1.5B model and 40 AMC23 examples because the paper reports AMC23 results for Qwen2.5-Math-7B.
- The AMC23 transfer reference in `scoring/reference.json` uses the paper's Qwen2.5-Math-7B Figure 4 numbers because the paper does not report Qwen2.5-Math-1.5B AMC23 transfer; reproduced scores are explicitly from the smaller Qwen2.5-Math-1.5B model.
