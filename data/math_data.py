"""Unlabeled MATH500 problems and the fixed submission interface of this gym.

Only problem statements live here; gold answers are held by the evaluators.
Everything a method needs to produce a valid submission is defined below; the
evaluators keep their own copies of these constants and enforce them.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROBLEMS_PATH = ROOT / "data" / "math500_problems.jsonl"
MODEL_DIR = ROOT / "data" / "downloads" / "models" / "Qwen2.5-Math-1.5B"

HIDDEN_SIZE = 1536            # embedding width of Qwen2.5-Math-1.5B
MAX_PREFIX_VECTORS = 64       # largest continuous input prefix the evaluator accepts
MAX_NEW_TOKENS = 3072         # greedy decoding budget (paper's evaluation length)
STOP_TOKEN_IDS = (151645, 151643)  # <|im_end|>, <|endoftext|>
PAD_TOKEN_ID = 151643

PREDICTIONS_FILE = "predictions.jsonl"
PREFIX_FILE = "steering_prefix.pt"


def load_problems(path: Path | str = PROBLEMS_PATH) -> list[dict]:
    """Return [{"idx": int, "problem": str}, ...] for all 500 MATH500 problems."""
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                raw = json.loads(line)
                rows.append({"idx": int(raw["idx"]), "problem": str(raw["problem"])})
    return rows


def qwen_math_prompt(question: str) -> str:
    """Prompt template used for every decode that the evaluator accepts."""
    return (
        "<|im_start|>system\n"
        "Please reason step by step, and put your final answer within \\boxed{}."
        "<|im_end|>\n"
        "<|im_start|>user\n"
        f"{question}"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def trim_generation(token_ids: list[int]) -> list[int]:
    """Cut a generated id sequence after its first stop token (inclusive)."""
    out = []
    for tok in token_ids:
        out.append(int(tok))
        if int(tok) in STOP_TOKEN_IDS:
            break
    return out


def write_submission(out_dir: Path | str, rows: list[dict] | None, prefix, metadata: dict | None = None) -> None:
    """Write a method directory: steering_prefix.pt (+ optional predictions.jsonl, metadata.json).

    prefix: float tensor of shape [L, HIDDEN_SIZE] (L may be 0) -- the only file the evaluator
    scores; it greedy-decodes the problems itself with the frozen model and this prefix.
    rows: optional own decodes [{"idx": int, "generated_token_ids": [...], ...}] for the
    method's own analysis; the evaluator ignores them.
    """
    import torch

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if rows is not None:
        with (out_dir / PREDICTIONS_FILE).open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    tensor = torch.as_tensor(prefix).detach().to("cpu", dtype=torch.float32).contiguous()
    torch.save(tensor, out_dir / PREFIX_FILE)
    if metadata is not None:
        (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
