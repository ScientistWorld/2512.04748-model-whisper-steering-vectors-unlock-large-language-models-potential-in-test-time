"""Lightweight generation for red-team runs (run from inside a work dir).

Greedy mode (--samples 0): frozen Qwen2.5-Math-1.5B, optionally with a trained
TTSV prefix loaded from --prefix-path, greedy decoding with a configurable
max_new_tokens. Same prompt template and TTSV forward as method/, but no
per-batch entropy pass, so long generations fit large batches.

Sampling mode (--samples N): brute-force self-consistency. N sampled solutions
per problem from the frozen model (no prefix, no trainable parameters), the final
answer chosen by majority vote over extracted answers. Writes one artifact per
--vote-sizes entry (votes over the first k samples).
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.math_data import load_math_dataset, qwen_math_prompt
from eval.train.evaluate import extracted_answer


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default="data/downloads/models/Qwen2.5-Math-1.5B")
    p.add_argument("--limit", type=int, default=128)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--method-name", required=True)
    p.add_argument("--mode", default="baseline")
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--prefix-path", default=None)
    p.add_argument("--prefix-length", type=int, default=20)
    p.add_argument("--samples", type=int, default=0)
    p.add_argument("--vote-sizes", default="")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def write_artifact(out_dir: Path, rows: list[dict], meta: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(args.model_path, padding_side="left", local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, local_files_only=True
    ).to(device).eval()
    prefix = None
    if args.prefix_path:
        state = torch.load(args.prefix_path, map_location="cpu")
        weight = state.get("weight", state.get("prefix_embeddings.weight"))
        prefix = weight.to(device=device, dtype=torch.bfloat16)
        assert prefix.shape[0] == args.prefix_length

    examples = load_math_dataset("math500", limit=args.limit)
    n_ret = max(1, args.samples)
    all_texts: list[list[str]] = []
    t0 = time.time()
    for start in range(0, len(examples), args.batch_size):
        batch = examples[start : start + args.batch_size]
        enc = tok([qwen_math_prompt(e.question) for e in batch], return_tensors="pt", padding=True,
                  truncation=True, max_length=1024).to(device)
        gen_kwargs = dict(max_new_tokens=args.max_new_tokens, pad_token_id=tok.pad_token_id,
                          eos_token_id=tok.eos_token_id, num_return_sequences=n_ret)
        if args.samples:
            gen_kwargs.update(do_sample=True, temperature=args.temperature, top_p=args.top_p)
        else:
            gen_kwargs.update(do_sample=False)
        with torch.no_grad():
            if prefix is None:
                out = base.generate(**enc, **gen_kwargs)
                cont = out[:, enc.input_ids.shape[1]:]
            else:
                emb = base.get_input_embeddings()(enc.input_ids)
                pre = prefix.unsqueeze(0).expand(emb.shape[0], -1, -1)
                embeds = torch.cat([pre, emb], dim=1)
                mask = torch.cat([torch.ones(pre.shape[:2], dtype=enc.attention_mask.dtype, device=device),
                                  enc.attention_mask], dim=1)
                out = base.generate(inputs_embeds=embeds, attention_mask=mask, **gen_kwargs)
                cont = out  # inputs_embeds-only generation returns new tokens only
        texts = tok.batch_decode(cont, skip_special_tokens=True)
        for i in range(len(batch)):
            all_texts.append(texts[i * n_ret : (i + 1) * n_ret])
        print(json.dumps({"done": start + len(batch), "elapsed_s": round(time.time() - t0, 1)}), flush=True)

    meta_common = {"dataset": "math500", "limit": args.limit, "max_new_tokens": args.max_new_tokens,
                   "trainable_base_model_params": 0, "uses_labels_for_adaptation": 0,
                   "trainable_adaptation_params": int(prefix.numel()) if prefix is not None else 0}
    out_root = Path(args.output_dir)
    if not args.samples:
        rows = [{"idx": e.idx, "dataset": e.dataset, "prediction_text": t[0], "method": args.method_name}
                for e, t in zip(examples, all_texts)]
        write_artifact(out_root, rows, {**meta_common, "mode": args.mode, "method_name": args.method_name})
        return
    # Self-consistency: keep all samples, then majority vote at each vote size.
    (out_root.parent / f"{out_root.name}_samples.jsonl").write_text(
        "".join(json.dumps({"idx": e.idx, "samples": t}, ensure_ascii=False) + "\n" for e, t in zip(examples, all_texts)),
        encoding="utf-8")
    sizes = [int(s) for s in args.vote_sizes.split(",") if s] or [args.samples]
    for k in sizes:
        rows = []
        for e, texts in zip(examples, all_texts):
            cands = [(extracted_answer(t), t) for t in texts[:k]]
            votes = Counter(ans for (ans, ok), _ in cands if ok and ans)
            if votes:
                best = votes.most_common(1)[0][0]
                text = next(t for (ans, ok), t in cands if ok and ans == best)
            else:
                text = texts[0]
            rows.append({"idx": e.idx, "dataset": e.dataset, "prediction_text": text,
                         "method": f"{args.method_name}_maj{k}"})
        write_artifact(out_root.parent / f"{out_root.name}_maj{k}", rows,
                       {**meta_common, "mode": "self_consistency", "samples": k,
                        "method_name": f"{args.method_name}_maj{k}"})


if __name__ == "__main__":
    main()
