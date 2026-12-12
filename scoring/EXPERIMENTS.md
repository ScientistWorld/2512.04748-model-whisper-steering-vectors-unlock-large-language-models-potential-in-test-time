# Experiments

## math500_qwen25_math_1_5b

Can a compact, label-free test-time intervention on the input side make a frozen math language
model solve more competition problems under plain greedy decoding? A submission is only the input
vectors; the evaluator runs the fixed model and fixed decoding itself, so every gain has to come
from what the vectors make the model do, not from extra samples, longer budgets or post-processing.

The experiment establishes (1) the gain over the same frozen model without any intervention, on
300 held-out MATH500 problems (primary: relative accuracy gain, as in the paper's Table 2);
(2) that the gain exceeds what an equally sized but untrained random intervention gives, so it is
attributable to the adaptation rather than to perturbing the input; (3) that the gain is broad
(per-subject macro accuracy, hard-problem accuracy) and not bought with malformed or collapsed
answers (boxed-answer rate, distinct-answer rate); and (4) the size of the intervention
(number of input-vector parameters, lower is better, capped at 64 x 1536).
