# Overview

The paper studies lightweight test-time adaptation for mathematical reasoning: instead of
updating a language model's weights, it optimises a small continuous prefix in embedding space on
the unlabeled test prompts, and then decodes greedily with that prefix prepended.

This gym packages the paper's Qwen2.5-Math-1.5B / MATH500 setting (Table 2). A submission is a
prefix tensor; the evaluator performs the paper's inference step itself (greedy, 3072 new tokens)
and scores answer accuracy on 300 held-out problems against a frozen-model baseline and an
untrained-random-prefix control that it holds. The reference reproduction of the paper's method is
in `method/` and is scored like any other submission.
