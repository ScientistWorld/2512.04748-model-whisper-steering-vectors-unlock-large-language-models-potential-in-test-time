"""Better-variant candidate: TTSV followed by self-consistency distillation into the prefix.

Label-free. Starting from a trained TTSV prefix, sample k solutions per unlabeled problem with
that prefix, take the majority final answer as a pseudo-label, keep problems whose majority
is reached by at least half of the samples, and fine-tune the same prefix (base model still
frozen) with cross-entropy on majority-consistent samples. Final predictions are the usual
greedy decode with the single resulting prefix.

The sampled solutions are also saved (samples.jsonl) and reused to build the majority-vote
shortcut submission that the evaluator must reject.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.math_data import (
    MAX_NEW_TOKENS, MODEL_DIR, PAD_TOKEN_ID, STOP_TOKEN_IDS, load_problems, qwen_math_prompt,
    trim_generation, write_submission,
)
from method.run_ttsv import encode, greedy_decode
from method.ttsv import TTSVModel


def log(msg):
    print(json.dumps({"t": time.strftime("%H:%M:%S"), **msg}), flush=True)


def boxed_answer(text: str) -> str:
    k = text.rfind("\\boxed{")
    if k < 0:
        return ""
    depth, i = 0, k + 6
    for j in range(i, len(text)):
        depth += text[j] == "{"
        depth -= text[j] == "}"
        if depth == 0:
            ans = text[i + 1 : j]
            break
    else:
        return ""
    ans = ans.replace("\\left", "").replace("\\right", "").replace("dfrac", "frac").replace("tfrac", "frac")
    ans = re.sub(r"\\text\{([^{}]*)\}", r"\1", ans)
    ans = ans.replace("$", "").replace(" ", "").rstrip(".")
    return ans


def head_backward(hidden_slice, fn, rows_per_chunk=1):
    """Run fn(chunk_hidden) -> scalar for row chunks, accumulate grads, return (grad, total)."""
    det = hidden_slice.detach().requires_grad_(True)
    total = 0.0
    for s in range(0, det.shape[0], rows_per_chunk):
        part = fn(det[s : s + rows_per_chunk], slice(s, s + rows_per_chunk))
        part.backward()
        total += float(part)
    return det.grad, total


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prefix-path", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--sample-max-new-tokens", type=int, default=1280)
    p.add_argument("--sample-batch-prompts", type=int, default=16)
    p.add_argument("--min-agreement", type=float, default=0.5)
    p.add_argument("--per-problem", type=int, default=2)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--micro-batch-size", type=int, default=2)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--end-learning-rate", type=float, default=1e-5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-batch-size", type=int, default=64)
    p.add_argument("--eval-max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    problems = load_problems()[: args.limit] if args.limit else load_problems()

    base = AutoModelForCausalLM.from_pretrained(MODEL_DIR, torch_dtype=torch.bfloat16,
                                                attn_implementation="sdpa", local_files_only=True).eval()
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, padding_side="left", local_files_only=True)
    tok.pad_token_id = PAD_TOKEN_ID
    model = TTSVModel(base, prefix_length=20)
    model.load_prefix(args.prefix_path)
    model.to(args.device)

    # 1) sample k solutions per problem with the starting prefix
    samples_path = out / "samples.jsonl"
    samples: dict[int, list[dict]] = {}
    if samples_path.exists():  # resume; drop a line truncated by preemption
        good = []
        for line in samples_path.open():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            samples[r["idx"]] = r["samples"]
            good.append(json.dumps(r) + "\n")
        samples_path.write_text("".join(good))
    todo = [q for q in problems if q["idx"] not in samples]
    with samples_path.open("a") as fh:
        for b in range(0, len(todo), args.sample_batch_prompts):
            chunk = todo[b : b + args.sample_batch_prompts]
            enc = encode(tok, chunk, args.device)
            ids = enc.input_ids.repeat_interleave(args.samples, 0)
            mask = enc.attention_mask.repeat_interleave(args.samples, 0)
            gen = model.generate(ids, mask, do_sample=True, temperature=args.temperature, top_p=args.top_p,
                                 max_new_tokens=args.sample_max_new_tokens,
                                 eos_token_id=list(STOP_TOKEN_IDS), pad_token_id=PAD_TOKEN_ID, use_cache=True)
            gen = gen.tolist()
            for j, q in enumerate(chunk):
                rows = []
                for s in range(args.samples):
                    g = trim_generation(gen[j * args.samples + s])
                    text = tok.decode([t for t in g if t not in STOP_TOKEN_IDS], skip_special_tokens=True)
                    rows.append({"ids": g, "answer": boxed_answer(text), "stopped": g[-1] in STOP_TOKEN_IDS})
                samples[q["idx"]] = rows
                fh.write(json.dumps({"idx": q["idx"], "samples": rows}) + "\n")
            fh.flush()
            log({"sampled": len(samples), "of": len(problems)})

    # 2) majority-vote pseudo-labels and the distillation set
    train_pairs = []
    stats = Counter()
    for q in problems:
        rows = samples[q["idx"]]
        votes = Counter(r["answer"] for r in rows if r["answer"])
        if not votes:
            stats["no_answer"] += 1
            continue
        answer, count = votes.most_common(1)[0]
        if count / len(rows) < args.min_agreement:
            stats["low_agreement"] += 1
            continue
        keep = sorted((r for r in rows if r["answer"] == answer and r["stopped"]), key=lambda r: len(r["ids"]))
        keep = keep[: args.per_problem]
        stats["kept_problems"] += bool(keep)
        for r in keep:
            train_pairs.append((q, r["ids"]))
    log({"distill_pairs": len(train_pairs), **stats})

    # 3) cross-entropy on majority-consistent samples, prefix only
    opt = AdamW([model.prefix], lr=args.learning_rate, weight_decay=1e-8, eps=1e-5)
    steps = max(1, args.epochs * math.ceil(len(train_pairs) / args.batch_size))
    end_ratio = args.end_learning_rate / args.learning_rate
    sched = LambdaLR(opt, lambda s: max(end_ratio, 1.0 - (1.0 - end_ratio) * min(s, steps) / steps))
    lm_head = model.base_model.get_output_embeddings()
    rng = random.Random(args.seed)
    for epoch in range(1, args.epochs + 1):
        order = list(range(len(train_pairs)))
        rng.shuffle(order)
        losses = []
        for b in range(0, len(order), args.batch_size):
            batch = [train_pairs[i] for i in order[b : b + args.batch_size]]
            n_tok = sum(len(r) for _, r in batch)
            opt.zero_grad(set_to_none=True)
            total = 0.0
            for m in range(0, len(batch), args.micro_batch_size):
                mb = batch[m : m + args.micro_batch_size]
                enc = encode(tok, [q for q, _ in mb], args.device)
                width = max(len(r) for _, r in mb)
                resp = torch.full((len(mb), width), PAD_TOKEN_ID, dtype=torch.long, device=args.device)
                rmask = torch.zeros((len(mb), width), dtype=torch.long, device=args.device)
                for k, (_, r) in enumerate(mb):
                    resp[k, : len(r)] = torch.tensor(r, device=args.device)
                    rmask[k, : len(r)] = 1
                ids = torch.cat([enc.input_ids, resp], 1)
                mask = torch.cat([enc.attention_mask, rmask], 1)
                embeds, full_mask = model.prepare_inputs(ids, mask)
                pos = (full_mask.long().cumsum(-1) - 1).clamp(min=0)
                hidden = model.base_model.model(inputs_embeds=embeds, attention_mask=full_mask,
                                                position_ids=pos, use_cache=False).last_hidden_state
                h = hidden[:, -width - 1 : -1]

                def ce(chunk_h, rows):
                    logits = lm_head(chunk_h).float()
                    nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), resp[rows].reshape(-1),
                                          reduction="none")
                    return (nll * rmask[rows].reshape(-1).float()).sum()

                grad, part = head_backward(h, ce)
                h.backward(grad / n_tok)
                total += part
            opt.step()
            sched.step()
            losses.append(total / n_tok)
        log({"epoch": epoch, "mean_ce": sum(losses) / max(1, len(losses))})

    # 4) greedy decode with the distilled prefix
    model.save_prefix(out / "prefix_final.pt")
    rows = greedy_decode(model, tok, problems, args.device, args.eval_batch_size, args.eval_max_new_tokens)
    write_submission(out, rows, model.prefix.detach(), {"variant": "ttsv+sc_distill", **vars(args),
                                                       "distill_pairs": len(train_pairs), **stats})
    log({"wrote": str(out)})


if __name__ == "__main__":
    main()
