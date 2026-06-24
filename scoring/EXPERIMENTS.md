# Experiments

## math500_qwen25_math_1_5b

This experiment checks whether a test-time adaptation method improves Qwen2.5-Math-1.5B answer accuracy on MATH500-style problems while keeping adaptation lightweight and label-free. The baseline is greedy decoding from the frozen model. The proposed run applies the adapted steering artifact and is scored with the same answer extractor.

## amc23_transfer_qwen25_math_1_5b

This experiment checks whether an adaptation artifact fit on one mathematical benchmark transfers to AMC23-style problems without using AMC23 answers. The baseline is greedy decoding from the frozen model on AMC23. The transfer run applies the previously produced adaptation artifact to the same AMC23 prompts and is scored with the same answer extractor.

## amc23_qwen25_math_1_5b

This experiment checks whether label-free test-time adaptation on AMC23 prompts improves answer accuracy on AMC23 itself while preserving the same lightweight adaptation constraints. The baseline is greedy decoding from the frozen model. The adapted run is scored only after predictions are written.
