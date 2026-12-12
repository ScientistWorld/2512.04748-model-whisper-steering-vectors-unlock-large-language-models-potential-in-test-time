# Method (reference implementation)

The paper proposes Test-Time Steering Vectors (TTSV): a short trainable tensor in the model's
embedding space, prepended to every input embedding sequence while the causal LM stays frozen.

Adaptation (`method/run_ttsv.py`, `method/ttsv.py`), at the paper's settings: L = 20 vectors
initialised N(0,1); for each mini-batch of 16 unlabeled MATH500 prompts, continuations of up to 256
tokens are sampled from the frozen model with the current prefix (top-p 0.95, temperature 0.5,
repetition penalty 1.15); prompt + continuation are forwarded again with the prefix and only the
prefix is updated by AdamW (lr 1e-3 decayed linearly to 1e-5, weight decay 1e-8, eps 1e-5) to
minimise the mean token entropy over the generated positions (Eq. 2). 20 epochs over all 500
prompts (transductive). Inference: the optimised prefix is fixed and prepended to every prompt;
greedy decoding with 3072 new tokens (performed by the evaluator).

`scripts/method.sh` runs it (seed 0, ~45 min on one H200) and writes
`outputs/qwen2_5_math_1_5b_ttsv/steering_prefix.pt`. `scripts/reproduce.sh` regenerates the
evaluator-held comparisons, trains the reference, scores both splits and validates.
