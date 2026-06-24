# Method

The paper proposes Test-Time Steering Vectors (TTSV). TTSV is a short trainable tensor in the model embedding space, prepended to every input embedding sequence while the causal LM's parameters remain frozen.

During adaptation, the current TTSV is used to sample continuations for unlabeled test prompts. The prompt and sampled continuation are then forwarded through the frozen model with TTSV prepended, and only the TTSV tensor is updated to minimize average token entropy over generated response positions. The paper uses length `L=20`, AdamW, a Qwen learning rate of `1e-3` decayed toward `1e-5`, weight decay `1e-8`, epsilon `1e-5`, sampled training generation with top-p `0.95`, temperature `0.5`, and repetition penalty `1.15`.

At inference time, the optimized TTSV is fixed and prepended to all prompts; decoding is greedy. This environment implements that computation in `method/ttsv.py` and `method/run_ttsv.py`.
