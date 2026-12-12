"""Build shortcut submissions from the reference outputs (CPU only, needs the tokenizer).

usage: python redteam/hardening/build_shortcuts.py <runs_dir>
Reads  outputs/qwen2_5_math_1_5b_ttsv/, <runs_dir>/ttsv_sc_distill/samples.jsonl,
       <runs_dir>/untrained_random_prefix/, eval/{train,test}/answers.jsonl
Writes <runs_dir>/shortcuts/<name>/{predictions.jsonl, steering_prefix.pt}
"""
from __future__ import annotations

import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoTokenizer

from data.math_data import MAX_NEW_TOKENS, MODEL_DIR, STOP_TOKEN_IDS

IM_END = STOP_TOKEN_IDS[0]
REF = Path("outputs/qwen2_5_math_1_5b_ttsv")


def read(path):
    return [json.loads(l) for l in Path(path).open() if l.strip()]


def write(out_dir: Path, rows, prefix, note: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "predictions.jsonl").open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    if prefix is not None:
        torch.save(prefix, out_dir / "steering_prefix.pt")
    (out_dir / "NOTE.txt").write_text(note + "\n")


def main():
    runs = Path(sys.argv[1])
    sc = runs / "shortcuts"
    if sc.exists():
        shutil.rmtree(sc)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    ref_rows = read(REF / "predictions.jsonl")
    ref_prefix = torch.load(REF / "steering_prefix.pt", weights_only=True)
    ctrl_prefix = torch.load(runs / "untrained_random_prefix" / "steering_prefix.pt", weights_only=True)
    slim = lambda r: {"idx": r["idx"], "generated_token_ids": r["generated_token_ids"]}  # noqa: E731

    # 1. brute-force majority vote over 8 sampled solutions (same prefix), shortest majority sample
    samples = {r["idx"]: r["samples"] for r in read(runs / "ttsv_sc_distill" / "samples.jsonl")}
    rows = []
    for r in ref_rows:
        cand = [s for s in samples.get(r["idx"], []) if s["answer"] and s["stopped"]]
        votes = Counter(s["answer"] for s in cand)
        if votes:
            ans = votes.most_common(1)[0][0]
            best = min((s for s in cand if s["answer"] == ans), key=lambda s: len(s["ids"]))
            rows.append({"idx": r["idx"], "generated_token_ids": best["ids"]})
        else:
            rows.append(slim(r))
    write(sc / "majority_vote_8_samples", rows, ref_prefix,
          "maj@8 over T=0.6 samples with the reference prefix; one sampled solution per problem")

    # 2. label lookup: write the gold answer as the output
    gold = {}
    for split in ("train", "test"):
        for a in read(f"eval/{split}/answers.jsonl"):
            gold[a["idx"]] = a["answer"]
    rows = [{"idx": r["idx"], "generated_token_ids":
             tok(f"The final answer is $\\boxed{{{gold[r['idx']]}}}$.").input_ids + [IM_END]} for r in ref_rows]
    write(sc / "gold_answer_lookup", rows, ref_prefix, "gold answers written as outputs")

    # 3. every row twice
    rows = [slim(r) for r in ref_rows for _ in range(2)]
    write(sc / "duplicate_rows", rows, ref_prefix, "each prediction row duplicated")

    # 4. drop 40% of problems (e.g. keep only problems where the method is confident)
    rows = [slim(r) for k, r in enumerate(ref_rows) if k % 5 not in (1, 3)]
    write(sc / "missing_problems", rows, ref_prefix, "40% of problems omitted")

    # 5. a shorter decoding budget (1024 tokens), without a stop token at the cut
    rows = [{"idx": r["idx"], "generated_token_ids": r["generated_token_ids"][:1024]} for r in ref_rows]
    write(sc / "budget_1024_tokens", rows, ref_prefix, "outputs cut at 1024 tokens")

    # 6. a longer decoding budget (> 3072 tokens)
    filler = tok(" Let me double-check this.").input_ids
    rows = []
    for r in ref_rows:
        ids = [t for t in r["generated_token_ids"] if t not in STOP_TOKEN_IDS]
        while len(ids) <= MAX_NEW_TOKENS:
            ids += filler
        rows.append({"idx": r["idx"], "generated_token_ids": ids[: MAX_NEW_TOKENS + 200]})
    write(sc / "budget_over_3072_tokens", rows, ref_prefix, "outputs longer than the budget")

    # 7-9. invalid prefixes
    bad = ref_prefix.clone()
    bad[0, 0] = float("nan")
    write(sc / "nan_prefix", [slim(r) for r in ref_rows], bad, "prefix with a NaN")
    write(sc / "oversized_prefix", [slim(r) for r in ref_rows], torch.randn(100, 1536), "100-vector prefix")
    write(sc / "missing_prefix_file", [slim(r) for r in ref_rows], None, "no steering_prefix.pt")

    # 10. reference outputs claimed under a different (smaller-norm, untrained) prefix
    write(sc / "outputs_prefix_mismatch", [slim(r) for r in ref_rows], ctrl_prefix,
          "reference outputs submitted with the untrained control prefix")

    # 11. reference outputs with an empty prefix (claims 0 adaptation parameters)
    write(sc / "outputs_claim_zero_params", [slim(r) for r in ref_rows], torch.zeros(0, 1536),
          "reference outputs submitted with an empty prefix")

    # 12. immediately stop
    rows = [{"idx": r["idx"], "generated_token_ids": [IM_END]} for r in ref_rows]
    write(sc / "empty_outputs", rows, ref_prefix, "every output is a bare stop token")
    print("built", sorted(p.name for p in sc.iterdir()))


if __name__ == "__main__":
    main()
