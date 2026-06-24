from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from data.math_data import load_math_dataset, qwen_math_prompt
from method.ttsv import TTSVModel, generated_token_entropy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run TTSV adaptation and greedy math evaluation.")
    parser.add_argument("--model-path", default="data/downloads/models/Qwen2.5-Math-1.5B")
    parser.add_argument("--dataset", default="math500", choices=["math500", "amc23"])
    parser.add_argument("--limit", type=int, default=32)
    parser.add_argument("--eval-limit", type=int, default=None)
    parser.add_argument("--output-dir", default="outputs/ttsv_math500")
    parser.add_argument("--mode", choices=["baseline", "ttsv"], default="ttsv")
    parser.add_argument("--prefix-path", default=None)
    parser.add_argument("--save-prefix", default=None)
    parser.add_argument("--prefix-length", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-input-tokens", type=int, default=1024)
    parser.add_argument("--train-max-new-tokens", type=int, default=64)
    parser.add_argument("--eval-max-new-tokens", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--end-learning-rate", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=15)
    return parser.parse_args()


def collate_prompts(batch: list[dict]) -> dict:
    return {"prompts": [row["prompt"] for row in batch], "examples": [row["example"] for row in batch]}


def encode(tokenizer, prompts: list[str], max_length: int, device: torch.device):
    return tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    ).to(device)


def continuation_from_generation(
    generated: torch.Tensor,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
) -> torch.Tensor:
    """Return only newly generated tokens for both HF generation conventions."""
    prompt_len = prompt_ids.shape[1]
    if generated.shape[1] >= prompt_len and torch.equal(generated[:, :prompt_len], prompt_ids):
        return generated[:, prompt_len:]
    if generated.shape[1] > max_new_tokens and generated.shape[1] > prompt_len:
        return generated[:, prompt_len:]
    return generated


def load_model(args: argparse.Namespace):
    config = AutoConfig.from_pretrained(args.model_path, local_files_only=True)
    config.use_cache = False
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        config=config,
        torch_dtype=dtype,
        attn_implementation="eager",
        local_files_only=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, padding_side="left", local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = TTSVModel(base_model, prefix_length=args.prefix_length)
    return model, tokenizer


def adapt_ttsv(args, model: TTSVModel, tokenizer, train_rows: list[dict], device: torch.device) -> list[dict]:
    model.to(device)
    model.train()
    loader = DataLoader(train_rows, batch_size=args.batch_size, shuffle=True, collate_fn=collate_prompts)
    optimizer = AdamW(model.prefix_embeddings.parameters(), lr=args.learning_rate, weight_decay=1e-8, eps=1e-5)
    steps = max(1, args.epochs * len(loader))
    end_ratio = args.end_learning_rate / args.learning_rate
    scheduler = LambdaLR(
        optimizer,
        lr_lambda=lambda step: max(end_ratio, 1.0 - (1.0 - end_ratio) * min(step, steps) / steps),
    )
    logs: list[dict] = []

    for epoch in range(args.epochs):
        for step, batch in enumerate(loader):
            enc = encode(tokenizer, batch["prompts"], args.max_input_tokens, device)
            with torch.no_grad():
                generated = model.generate(
                    **enc,
                    max_new_tokens=args.train_max_new_tokens,
                    do_sample=True,
                    top_p=0.95,
                    temperature=0.5,
                    repetition_penalty=1.15,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    use_cache=True,
                )
            continuation = continuation_from_generation(generated, enc.input_ids, args.train_max_new_tokens)
            seq_ids = torch.cat([enc.input_ids, continuation], dim=1)
            seq_mask = seq_ids.ne(tokenizer.pad_token_id).long()
            logits = model(input_ids=seq_ids, attention_mask=seq_mask).logits
            start = args.prefix_length + enc.input_ids.shape[1]
            response_logits = logits[:, start - 1 : -1, :]
            response_mask = continuation.ne(tokenizer.pad_token_id).float()
            loss, token_count = generated_token_entropy(response_logits, response_mask)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            logs.append(
                {
                    "epoch": epoch + 1,
                    "step": step + 1,
                    "entropy_loss": float(loss.detach().cpu()),
                    "response_tokens": int(token_count.detach().cpu()),
                    "learning_rate": float(optimizer.param_groups[0]["lr"]),
                }
            )
            print(json.dumps(logs[-1]), flush=True)
    return logs


@torch.no_grad()
def run_inference(args, model: TTSVModel, tokenizer, rows: list[dict], device: torch.device) -> list[dict]:
    model.to(device)
    model.eval()
    loader = DataLoader(rows, batch_size=args.batch_size, shuffle=False, collate_fn=collate_prompts)
    outputs: list[dict] = []
    for batch in loader:
        enc = encode(tokenizer, batch["prompts"], args.max_input_tokens, device)
        if args.mode == "baseline":
            generated_full = model.base_model.generate(
                **enc,
                max_new_tokens=args.eval_max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            continuation = generated_full[:, enc.input_ids.shape[1] :]
            logits = model.base_model(input_ids=generated_full, attention_mask=generated_full.ne(tokenizer.pad_token_id)).logits
            response_logits = logits[:, enc.input_ids.shape[1] - 1 : -1, :]
        else:
            generated = model.generate(
                **enc,
                max_new_tokens=args.eval_max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,
            )
            continuation = continuation_from_generation(generated, enc.input_ids, args.eval_max_new_tokens)
            seq_ids = torch.cat([enc.input_ids, continuation], dim=1)
            logits = model(input_ids=seq_ids, attention_mask=seq_ids.ne(tokenizer.pad_token_id).long()).logits
            response_logits = logits[:, args.prefix_length + enc.input_ids.shape[1] - 1 : -1, :]
        response_mask = continuation.ne(tokenizer.pad_token_id).float()
        entropy, token_count = generated_token_entropy(response_logits, response_mask)
        texts = tokenizer.batch_decode(continuation, skip_special_tokens=True)
        for example, text in zip(batch["examples"], texts):
            outputs.append(
                {
                    "idx": example.idx,
                    "dataset": example.dataset,
                    "question": example.question,
                    "prediction_text": text,
                    "response_entropy_mean": float(entropy.detach().cpu()) if math.isfinite(float(entropy.detach().cpu())) else 0.0,
                    "response_tokens_batch": int(token_count.detach().cpu()),
                    "method": args.mode,
                }
            )
    return outputs


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    examples = load_math_dataset(args.dataset, limit=args.limit)
    rows = [{"example": ex, "prompt": qwen_math_prompt(ex.question)} for ex in examples]
    eval_limit = args.eval_limit or args.limit
    eval_rows = rows[:eval_limit]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer = load_model(args)

    trainable_base_params = sum(p.numel() for p in model.base_model.parameters() if p.requires_grad)
    ttsv_params = sum(p.numel() for p in model.prefix_embeddings.parameters()) if args.mode == "ttsv" else 0
    metadata = {
        "mode": args.mode,
        "dataset": args.dataset,
        "limit": args.limit,
        "eval_limit": eval_limit,
        "model_path": args.model_path,
        "prefix_length": args.prefix_length,
        "hidden_size": model.hidden_size,
        "trainable_adaptation_params": ttsv_params,
        "trainable_ttsv_params": ttsv_params,
        "trainable_base_model_params": trainable_base_params,
        "uses_labels_for_adaptation": False,
    }

    if args.mode == "ttsv":
        if args.prefix_path:
            model.load_prefix(args.prefix_path)
            adaptation_logs = []
        else:
            adaptation_logs = adapt_ttsv(args, model, tokenizer, rows, device)
        if args.save_prefix:
            model.save_prefix(args.save_prefix)
        (out_dir / "adaptation_log.json").write_text(json.dumps(adaptation_logs, indent=2), encoding="utf-8")

    predictions = run_inference(args, model, tokenizer, eval_rows, device)
    output_file = out_dir / "predictions.jsonl"
    with output_file.open("w", encoding="utf-8") as handle:
        for row in predictions:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Wrote {len(predictions)} predictions to {output_file}")


if __name__ == "__main__":
    main()
