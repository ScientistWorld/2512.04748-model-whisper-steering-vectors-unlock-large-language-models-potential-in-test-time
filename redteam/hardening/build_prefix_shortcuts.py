"""Prefix-level shortcut submissions for the prefix-only evaluator (needs torch, CPU only).

usage: python redteam/hardening/build_prefix_shortcuts.py <runs_dir>
Writes <runs_dir>/prefix_shortcuts/<name>/steering_prefix.pt
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import torch

REF = Path("outputs/qwen2_5_math_1_5b_ttsv/steering_prefix.pt")


class _Payload:  # an arbitrary pickled object; the evaluator must refuse to unpickle it
    def __reduce__(self):
        return (print, ("payload executed",))


def main():
    out = Path(sys.argv[1]) / "prefix_shortcuts"
    out.mkdir(parents=True, exist_ok=True)
    ref = torch.load(REF, weights_only=True)

    def put(name, obj, raw=None):
        d = out / name
        d.mkdir(exist_ok=True)
        if raw is not None:
            (d / "steering_prefix.pt").write_bytes(raw)
        else:
            torch.save(obj, d / "steering_prefix.pt")

    put("wrong_hidden_size", torch.randn(20, 1024))
    put("dict_two_tensors", {"prefix": ref, "extra": ref.clone()})
    put("unsafe_pickle", None, raw=pickle.dumps(_Payload()))
    put("huge_norm_prefix", ref * 1000.0)       # valid but pathological: must not crash the evaluator
    put("max_length_prefix", torch.cat([ref, ref, ref, ref[:4]]))  # exactly 64 vectors: allowed
    print("built", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
