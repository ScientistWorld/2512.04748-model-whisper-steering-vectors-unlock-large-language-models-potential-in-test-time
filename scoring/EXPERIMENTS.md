# Experiments

## math500_qwen25_math_1_5b

This experiment checks whether a test-time adaptation method improves Qwen2.5-Math-1.5B answer accuracy on MATH500-style problems while keeping adaptation lightweight and label-free. The baseline is greedy decoding from the same frozen model. Candidate methods submit prediction artifacts and metadata, then the evaluator scores all artifacts with the same answer extractor and constraint checks.
