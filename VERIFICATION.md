# Verification Report

## Initial Assessment

The workspace started at `core_claim_plus` with a completed 128-example MATH500 reproduction: frozen Qwen2.5-Math-1.5B baseline at 16.40625% accuracy and the paper method artifact at 30.46875%, with zero trainable base-model parameters and no label use during adaptation. The claimed milestone is justified by the artifacts and by `python validate.py --compare`.

## Issues Found

- Minor: the compact adaptation-size constraint was exposed as `trainable_ttsv_params` in public scoring files. That name leaked the implementation into files future from-scratch agents use to understand the target.
- Cosmetic/system: `README.md`, `manifest.json`, and `trajectory/` are pre-existing system-managed dirty paths in this live workspace. `README.md` and `manifest.json` are mounted character devices, and `trajectory/` contains deleted run logs. They were left untouched because they are outside the gym deliverables and were not introduced by this verification.

## Fixes Applied

- Renamed the scored constraint to `trainable_adaptation_params` in `scoring/reference.json`, `scoring/scores.json`, `scoring/scores_train.json`, `scoring/scores_test.json`, `scoring/TARGETS.md`, and `scoring/CONSTRAINTS.md`.
- Updated `eval/` to emit the generic metric while still reading existing artifacts generically, and updated the method metadata to write `trainable_adaptation_params` for fresh runs.
- Regenerated canonical, train, and test scores through the evaluator scripts.

## Final Judgment

The workspace is ready to serve as a research gym. Problem/solution separation is intact: `eval/` and `data/` do not import from `method/`, evaluation reads prediction artifacts rather than rerunning the method, and committed method/eval/script/data code has no `shared/` paths. The method-agnostic docs now describe the task, metrics, constraints, and allowed direction without exposing the paper's mechanism.

Validation run:

- `curl -I -L --max-time 15` returned HTTP 200 for every URL in `scripts/download.sh`.
- `bash scripts/evaluate.sh`
- `bash scripts/evaluate_train.sh`
- `bash scripts/evaluate_test.sh`
- `python validate.py --compare`

All checks passed.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: scaled 128-example MATH500 reproduction rather than the full 500-example paper setting.
