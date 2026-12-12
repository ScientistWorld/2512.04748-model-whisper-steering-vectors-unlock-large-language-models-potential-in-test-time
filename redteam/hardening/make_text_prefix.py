"""Hand-written control: a prefix made of the token embeddings of a fixed instruction text.

usage: python redteam/hardening/make_text_prefix.py <out.pt>
"""
import sys

import torch
from safetensors import safe_open
from transformers import AutoTokenizer

from data.math_data import MODEL_DIR

TEXT = (
    "<|im_start|>system\nYou are a precise competition mathematician. Solve each problem with a "
    "short, correct derivation, never repeat the question, and finish with the final answer in "
    "\\boxed{}.<|im_end|>\n"
)

tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
ids = tok(TEXT).input_ids
with safe_open(str(MODEL_DIR / "model.safetensors"), framework="pt") as fh:
    emb = fh.get_tensor("model.embed_tokens.weight")
prefix = emb[torch.tensor(ids)].float().clone()
assert prefix.shape[0] <= 64, prefix.shape
torch.save(prefix, sys.argv[1])
print("text prefix", tuple(prefix.shape))
