# Overview

This paper studies lightweight test-time adaptation for LLM mathematical reasoning. Instead of updating model weights, it optimizes a small continuous prefix in embedding space on unlabeled test prompts by minimizing output entropy.

The packaged reproduction targets the paper's Qwen2.5-Math-1.5B MATH500 result. It provides a frozen baseline, the TTSV adaptation loop, and a method-independent evaluator that scores accuracy plus constraints proving the base model stayed frozen and no labels were used for adaptation.
