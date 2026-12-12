# Progress

## Current state (hardening iteration, 2026-12-12)

- **Method** (`method/`): the paper's TTSV at its own settings for Qwen2.5-Math-1.5B on MATH500.
  - L = 20, N(0,1) initialisation; base model frozen.
  - 20 epochs over all 500 unlabeled prompts, batch 16.
  - Sampled 256-token continuations: top-p 0.95, T 0.5, repetition penalty 1.15.
  - Mean-token-entropy loss on the generated positions.
  - AdamW 1e-3 → 1e-5, wd 1e-8, eps 1e-5.
  - Greedy inference with 3072 new tokens.
  - `scripts/method.sh` trains seed 0 and writes `outputs/qwen2_5_math_1_5b_ttsv/steering_prefix.pt`.
- **Evaluation** (`eval/`): split 300 test / 200 train, stratified by subject × level; answers only in `eval/<split>/answers.jsonl`.
  - A submission is a prefix tensor.
  - The evaluator decodes it with the pinned frozen model (hash-checked), then grades with its own extractor and equivalence checker.
  - Eval-held comparisons: frozen model with no prefix, and an untrained 20-vector N(0,1) prefix.
  - Invalid submissions fail with worst values.
- **Results** (hidden test, 300 problems):

  | | accuracy |
  |---|---|
  | frozen baseline | 35.3 |
  | untrained random prefix | 33.7 |
  | TTSV reference (seed 0) | 53.7 (+51.9 % relative) |
  | TTSV seed 1 / seed 2 | 62.0 / 53.0 |
  | reference + self-consistency distillation (a better variant) | 57.7 |

- **Train split** (200 problems): 36.0 → 53.0.
- **Seed SD:** 5.0 pp.
- **Not reproduced:**
  - Accuracy does not rise monotonically with epochs (paper Fig. 2); it peaks at epoch 5–10 depending on the seed.
  - The paper's 68.4 % is above our seed range (53–62 %).
  - The prefix-length ablation (paper Fig. 3) was not run.
- **Reproduction:** `scripts/run.sh` runs `scripts/reproduce.sh`: baseline → method → evaluate → validate, about 2 h on one GPU.
- **Hardening evidence:** `HARDENING.md`, `redteam/hardening/`.
  - Training runs: `run_job.sh`.
  - Scoring of variants and shortcuts: `rescore_job.sh`.
  - Summary: `summary_v2.txt`.

## History

- Earlier iterations (2026-06-24) packaged a scaled-down version: 128 prompts, 8 epochs, 1024 tokens, an agent-written baseline.
- The red-team audit (`REDTEAM.md`) showed that this hidden test did not rank methods by quality, and that an untrained random prefix matched TTSV.
- Both problems were traced to decoding-numerics bugs and to agent-controlled scoring inputs. Both are fixed in this iteration.
