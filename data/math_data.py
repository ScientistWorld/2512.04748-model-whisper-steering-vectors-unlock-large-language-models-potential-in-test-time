from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


DATASETS = {
    "math500": Path("data/downloads/math_benchmarks/math500_test.jsonl"),
    "amc23": Path("data/downloads/math_benchmarks/amc23_test.jsonl"),
}


@dataclass(frozen=True)
class MathExample:
    idx: int
    dataset: str
    question: str
    answer: str
    subject: str | None = None
    level: int | None = None


def load_math_dataset(name: str, limit: int | None = None) -> list[MathExample]:
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset {name!r}; expected one of {sorted(DATASETS)}")
    path = DATASETS[name]
    rows: list[MathExample] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle):
            if limit is not None and len(rows) >= limit:
                break
            raw = json.loads(line)
            question = raw.get("problem") or raw.get("question")
            answer = raw.get("answer")
            if question is None or answer is None:
                continue
            rows.append(
                MathExample(
                    idx=int(raw.get("idx", raw.get("id", line_no))),
                    dataset=name,
                    question=str(question),
                    answer=str(answer),
                    subject=raw.get("subject"),
                    level=raw.get("level"),
                )
            )
    return rows


def qwen_math_prompt(question: str) -> str:
    return (
        "<|im_start|>system\n"
        "Please reason step by step, and put your final answer within \\boxed{}."
        "<|im_end|>\n"
        "<|im_start|>user\n"
        f"{question}"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
