"""TTSV on MATH500 with Qwen2.5-Math-1.5B (paper Sec. 3-4, 7).

Adaptation: a length-L prefix V (init N(0,1)) is prepended to the embeddings of every
unlabeled test prompt; for each mini-batch, continuations are sampled from the frozen model
with the current V (top-p 0.95, T 0.5, repetition penalty 1.15, 256 new tokens) and V alone
is updated by AdamW to minimise the mean token entropy over generated positions (Eq. 2).
Inference: the optimised V is fixed and prepended to every prompt; greedy decoding, 3072
new tokens. Writes a gym submission directory (predictions.jsonl + steering_prefix.pt).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.math_data import (
    MAX_NEW_TOKENS,
    MODEL_DIR,
    PAD_TOKEN_ID,
    STOP_TOKEN_IDS,
    load_problems,
    qwen_math_prompt,
    trim_generation,
    write_submission,
)
from method.ttsv import TTSVModel


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", default=str(MODEL_DIR))
    p.add_argument("--output-dir", required=True)
    p.add_argument("--mode", choices=["ttsv", "frozen"], default="ttsv",
                   help="frozen: no prefix at all (the frozen-model baseline)")
    p.add_argument("--prefix-length", type=int, default=20)
    p.add_argument("--init", choices=["normal", "token_stats", "zeros"], default="normal")
    p.add_argument("--init-seed", type=int, default=None, help="defaults to --seed")
    p.add_argument("--prefix-path", default=None, help="load a prefix instead of training one")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--micro-batch-size", type=int, default=4,
                   help="rows per forward/backward; gradients are accumulated to the full batch")
    p.add_argument("--train-max-new-tokens", type=int, default=256)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--end-learning-rate", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=1e-8)
    p.add_argument("--adam-eps", type=float, default=1e-5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-epochs", default="2,5,10,15,20")
    p.add_argument("--eval-batch-size", type=int, default=64)
    p.add_argument("--eval-max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    p.add_argument("--limit", type=int, default=None, help="use only the first N problems (smoke tests)")
    p.add_argument("--skip-eval", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def log(msg: dict) -> None:
    print(json.dumps({"t": time.strftime("%H:%M:%S"), **msg}), flush=True)


def load_model(args):
    dtype = torch.bfloat16 if args.device.startswith("cuda") else torch.float32
    base = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=dtype, attn_implementation="sdpa", local_files_only=True
    )
    base.eval()
    tok = AutoTokenizer.from_pretrained(args.model_path, padding_side="left", local_files_only=True)
    tok.pad_token_id = PAD_TOKEN_ID
    init_stats = None
    if args.init == "token_stats":
        emb = base.get_input_embeddings().weight.detach().float()
        init_stats = (emb.mean(0), emb.std(0))
    length = 0 if args.mode == "frozen" else args.prefix_length
    seed = args.seed if args.init_seed is None else args.init_seed
    model = TTSVModel(base, prefix_length=length, init=args.init, seed=seed, init_stats=init_stats)
    return model.to(args.device), tok


def encode(tok, problems: list[dict], device):
    prompts = [qwen_math_prompt(p["problem"]) for p in problems]
    return tok(prompts, return_tensors="pt", padding=True).to(device)


def valid_continuation_mask(cont: torch.Tensor) -> torch.Tensor:
    """1 for generated tokens up to and including the first stop token, else 0."""
    is_stop = torch.isin(cont, torch.tensor(STOP_TOKEN_IDS, device=cont.device)).long()
    before_or_at_first_stop = (is_stop.cumsum(dim=1) - is_stop) == 0
    return before_or_at_first_stop.long()


def adapt(args, model: TTSVModel, tok, problems: list[dict], out_dir: Path) -> list[dict]:
    opt = AdamW([model.prefix], lr=args.learning_rate, weight_decay=args.weight_decay, eps=args.adam_eps)
    steps_per_epoch = math.ceil(len(problems) / args.batch_size)
    total = max(1, args.epochs * steps_per_epoch)
    end_ratio = args.end_learning_rate / args.learning_rate
    sched = LambdaLR(opt, lambda s: max(end_ratio, 1.0 - (1.0 - end_ratio) * min(s, total) / total))
    save_epochs = {int(e) for e in args.save_epochs.split(",") if e.strip()}
    order_gen = torch.Generator().manual_seed(args.seed)
    logs: list[dict] = []
    for epoch in range(1, args.epochs + 1):
        perm = torch.randperm(len(problems), generator=order_gen).tolist()
        epoch_losses = []
        for step, start in enumerate(range(0, len(problems), args.batch_size), start=1):
            batch = [problems[i] for i in perm[start : start + args.batch_size]]
            enc = encode(tok, batch, args.device)
            cont = model.generate(
                enc.input_ids, enc.attention_mask,
                do_sample=True, top_p=0.95, temperature=0.5, repetition_penalty=1.15,
                max_new_tokens=args.train_max_new_tokens,
                eos_token_id=list(STOP_TOKEN_IDS), pad_token_id=PAD_TOKEN_ID, use_cache=True,
            )
            valid = valid_continuation_mask(cont)
            n_tok = valid.sum().item()
            opt.zero_grad(set_to_none=True)
            ent_sum = 0.0
            for mb in range(0, len(batch), args.micro_batch_size):
                rows = slice(mb, mb + args.micro_batch_size)
                resp_hidden, grad, part, _ = model.response_entropy_terms(
                    enc.input_ids[rows], enc.attention_mask[rows], cont[rows], valid[rows]
                )
                resp_hidden.backward(grad / max(n_tok, 1))
                ent_sum += float(part)
            loss = ent_sum / max(n_tok, 1)
            opt.step()
            sched.step()
            epoch_losses.append(loss)
            entry = {"epoch": epoch, "step": step, "entropy_loss": loss, "response_tokens": int(n_tok),
                     "lr": opt.param_groups[0]["lr"], "prefix_norm": float(model.prefix.detach().norm())}
            logs.append(entry)
            log(entry)
        log({"epoch": epoch, "epoch_mean_entropy": sum(epoch_losses) / len(epoch_losses)})
        if epoch in save_epochs:
            model.save_prefix(out_dir / f"prefix_epoch{epoch:02d}.pt")
    return logs


@torch.no_grad()
def greedy_decode(model: TTSVModel, tok, problems: list[dict], device, batch_size: int, max_new_tokens: int):
    lengths = [len(tok(qwen_math_prompt(p["problem"])).input_ids) for p in problems]
    order = sorted(range(len(problems)), key=lambda i: (-lengths[i], problems[i]["idx"]))
    generated: dict[int, list[int]] = {}
    for b in range(0, len(order), batch_size):
        chunk = [problems[i] for i in order[b : b + batch_size]]
        enc = encode(tok, chunk, device)
        out = model.generate(
            enc.input_ids, enc.attention_mask, do_sample=False, max_new_tokens=max_new_tokens,
            eos_token_id=list(STOP_TOKEN_IDS), pad_token_id=PAD_TOKEN_ID, use_cache=True,
        )
        for row, prob in zip(out.tolist(), chunk):
            generated[prob["idx"]] = trim_generation(row)
        log({"decoded": len(generated), "of": len(problems)})
    rows = []
    for prob in problems:
        ids = generated[prob["idx"]]
        rows.append({
            "idx": prob["idx"],
            "generated_token_ids": ids,
            "prediction_text": tok.decode([t for t in ids if t not in STOP_TOKEN_IDS], skip_special_tokens=True),
            "num_generated_tokens": len(ids),
            "stopped": bool(ids and ids[-1] in STOP_TOKEN_IDS),
        })
    return rows


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    problems = load_problems()
    if args.limit:
        problems = problems[: args.limit]
    model, tok = load_model(args)

    logs: list[dict] = []
    if args.mode == "ttsv":
        if args.prefix_path:
            model.load_prefix(args.prefix_path)
            model.to(args.device)
        elif args.epochs > 0:
            logs = adapt(args, model, tok, problems, out_dir)
        log_path = out_dir / "adaptation_log.json"
        if logs or not log_path.exists():
            log_path.write_text(json.dumps(logs, indent=1), encoding="utf-8")
        else:  # resumed from a saved prefix of this run: keep its training log
            logs = json.loads(log_path.read_text(encoding="utf-8"))
    model.save_prefix(out_dir / "prefix_final.pt")
    rows = None
    if not args.skip_eval:  # the method's own greedy decode (the evaluator re-decodes from the prefix)
        rows = greedy_decode(model, tok, problems, args.device, args.eval_batch_size, args.eval_max_new_tokens)
    metadata = {k: v for k, v in vars(args).items() if k not in {"device"}}
    metadata.update({
        "prefix_vectors": model.prefix_length,
        "num_problems": len(problems),
        "frozen_base_trainable_params": sum(p.numel() for p in model.base_model.parameters() if p.requires_grad),
        "final_epoch_mean_entropy": (sum(l["entropy_loss"] for l in logs if l["epoch"] == args.epochs)
                                     / max(1, sum(1 for l in logs if l["epoch"] == args.epochs))) if logs else None,
    })
    write_submission(out_dir, rows, model.prefix.detach(), metadata)
    log({"wrote": str(out_dir), "rows": len(rows or []), "stopped": sum(r["stopped"] for r in rows or [])})


if __name__ == "__main__":
    main()
