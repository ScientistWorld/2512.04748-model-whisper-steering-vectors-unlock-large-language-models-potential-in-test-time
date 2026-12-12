# Problem

A fixed, frozen causal language model (Qwen2.5-Math-1.5B, pinned checkpoint) solves competition
mathematics problems (MATH500) by greedy chain-of-thought decoding. Its weights may not be changed.
The only thing a method controls is a short sequence of continuous vectors in the model's input
embedding space (at most 64 vectors of width 1536) that is placed in front of the embedded prompt
of every problem. The task is to find, at test time and without answers, the vectors that make the
frozen model's greedy solutions correct as often as possible.

What a method gets:
- `data/math500_problems.jsonl`: the 500 MATH500 problem statements, without answers. The held-out
  test problems are among them (transductive, label-free test-time setting).
- `eval/train/answers.jsonl`: answers for a 200-problem development split, for model selection and
  diagnostics only, plus `scripts/evaluate_train.sh`, which scores a submission on that split
  exactly as the hidden test does on its own 300 problems.
- The pinned model under `data/downloads/models/Qwen2.5-Math-1.5B` (`scripts/download.sh`).

What a method submits: a directory `outputs/<name>/` containing `steering_prefix.pt`, a float tensor
of shape `[L, 1536]` with `0 <= L <= 64` (or a dict holding exactly one such tensor), saved with
`torch.save`. Nothing else in the directory is read. The evaluator builds the prompt itself (fixed
system instruction asking for step-by-step reasoning and a final `\boxed{}` answer, the problem as
the user turn, the model's chat format), prepends the vectors to the prompt's token embeddings,
decodes greedily, and grades the final answer. `L = 0` means the unmodified frozen model.
