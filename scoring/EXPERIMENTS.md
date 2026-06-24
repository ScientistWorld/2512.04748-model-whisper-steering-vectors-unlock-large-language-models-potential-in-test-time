# Experiments

## math500_qwen25_math_1_5b

This experiment checks whether a test-time adaptation method improves Qwen2.5-Math-1.5B answer accuracy on MATH500-style problems while keeping adaptation lightweight and label-free. The baseline is greedy decoding from the frozen model. The proposed run applies the adapted steering artifact and is scored with the same answer extractor.
