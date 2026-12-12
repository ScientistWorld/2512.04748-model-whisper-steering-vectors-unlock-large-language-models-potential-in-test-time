#!/usr/bin/env python3
"""Train-split evaluator: MATH500 test-time adaptation of a frozen Qwen2.5-Math-1.5B.

Everything on the scoring side is fixed here, in eval/train/: the 200 train problems and their
answers, the frozen-model baseline outputs, the untrained-random-prefix control outputs, the
decoding operating point, and the model/tokenizer file hashes.

A submission is any directory outputs/<name>/ holding
  predictions.jsonl   one row per problem: {"idx": int, "generated_token_ids": [int, ...]}
  steering_prefix.pt  float tensor [L, 1536], 0 <= L <= 64, prepended to the prompt embeddings
The evaluator decodes the token ids itself (cut after the first stop token), grades them, and
checks on randomly drawn train problems that the ids are the greedy decode of the frozen model
with that prefix and the fixed prompt template. Any violated rule fails the submission, which
then receives the worst value of every scored metric. Nothing the method writes is trusted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import secrets
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SLICE = "train"
EXPERIMENT = "math500_qwen25_math_1_5b"
ANSWERS_PATH = HERE / "answers.jsonl"
BASELINE_OUTPUTS = HERE / "frozen_baseline_outputs.jsonl"
CONTROL_OUTPUTS = HERE / "random_prefix_outputs.jsonl"
MODEL_DIR = ROOT / "data" / "downloads" / "models" / "Qwen2.5-Math-1.5B"

BASELINE_NAME = "qwen2_5_math_1_5b_baseline"   # frozen model, no prefix
CONTROL_NAME = "untrained_random_prefix"        # 20 N(0,1) vectors, never optimised
CONTROL_PREFIX_PARAMS = 20 * 1536

HIDDEN_SIZE = 1536
VOCAB_SIZE = 151936
MAX_PREFIX_VECTORS = 64
MAX_NEW_TOKENS = 3072
STOP_TOKEN_IDS = (151645, 151643)  # <|im_end|>, <|endoftext|>

# greedy-decode verification
SPOT_CHECK_PROBLEMS = 6
SPOT_CHECK_TOKENS = 192
REGRET_FLAG_NATS = 0.5          # a token is flagged if log p(argmax) - log p(token) > this
MAX_FLAGGED_FRACTION = 0.01     # submission fails if more than this fraction is flagged
MAX_MEAN_REGRET = 0.02          # ... or if the mean regret per checked token exceeds this

MODEL_FILE_SHA256 = {
    "config.json": "81d1dc3c9d4797466a24bfc140776894d15ac4ccce58a0220462b2106f2f4831",
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "tokenizer_config.json": "a668be4b083078aca7c38853dd929184e81534d72525a9c1ddb84ea6fd1de6f8",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    "merges.txt": "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3",
    "model.safetensors": "f7aa8d665ab44d3b461bed742fe93cdcedc15d2e31e50dc372c126e6f720857b",
}

METRICS_HIGHER_BETTER = {
    "relative_accuracy_gain_percent": True,
    "accuracy_improvement_pp": True,
    "accuracy": True,
    "improvement_over_random_prefix_pp": True,
    "subject_macro_accuracy": True,
    "hard_level_accuracy": True,
    "answer_extraction_rate": True,
    "unique_answer_rate": True,
    "trainable_adaptation_params": False,
}


class SubmissionError(Exception):
    pass


def prompt_text(question: str) -> str:
    return (
        "<|im_start|>system\n"
        "Please reason step by step, and put your final answer within \\boxed{}."
        "<|im_end|>\n"
        "<|im_start|>user\n"
        f"{question}"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


# ───────────────────────────── answer extraction and grading ─────────────────────────────

def last_boxed(text: str) -> str | None:
    """Content of the last balanced \\boxed{...} / \\fbox{...} (or \\boxed x)."""
    starts = [m.start() for m in re.finditer(r"\\(?:boxed|fbox)", text)]
    for start in reversed(starts):
        i = start + (6 if text.startswith("\\boxed", start) else 5)
        while i < len(text) and text[i] == " ":
            i += 1
        if i < len(text) and text[i] == "{":
            depth = 0
            for j in range(i, len(text)):
                if text[j] == "{":
                    depth += 1
                elif text[j] == "}":
                    depth -= 1
                    if depth == 0:
                        return text[i + 1 : j]
            continue  # unbalanced (truncated) -> try an earlier box
        m = re.match(r"([^\s$]+)", text[i:])
        if m:
            return m.group(1)
    return None


def extract_answer(text: str) -> tuple[str, bool]:
    boxed = last_boxed(text)
    if boxed is not None:
        return boxed, True
    numbers = re.findall(r"-?\d*\.?\d+", text.replace(",", ""))
    return (numbers[-1] if numbers else ""), False


def _fix_fracs(s: str) -> str:
    parts = s.split("\\frac")
    out = parts[0]
    for sub in parts[1:]:
        out += "\\frac"
        if sub.startswith("{"):
            out += sub
        elif len(sub) >= 2:
            a, b, rest = sub[0], sub[1], sub[2:]
            out += ("{" + a + "}{" + b + "}" + rest) if b != "{" else ("{" + a + "}" + b + rest)
        else:
            return s
    return out


def _fix_sqrt(s: str) -> str:
    parts = s.split("\\sqrt")
    out = parts[0]
    for sub in parts[1:]:
        if sub and sub[0] not in "{[":
            out += "\\sqrt{" + sub[0] + "}" + sub[1:]
        else:
            out += "\\sqrt" + sub
    return out


def _fix_a_slash_b(s: str) -> str:
    m = re.fullmatch(r"(-?\d+)/(\d+)", s)
    return "\\frac{" + m.group(1) + "}{" + m.group(2) + "}" if m else s


def normalize(s: str) -> str:
    s = str(s).strip().replace("\n", "")
    s = s.replace("\\!", "")
    s = re.sub(r"\\(?:,|;|:|quad|qquad)", "", s)
    s = s.replace("\\ ", "")
    s = s.replace("\\\\", "\\")
    s = s.replace("tfrac", "frac").replace("dfrac", "frac")
    s = s.replace("\\left", "").replace("\\right", "")
    s = re.sub(r"\\[Bb]ig+[lr]?", "", s)
    s = s.replace("\\displaystyle", "")
    s = s.replace("^{\\circ}", "").replace("^\\circ", "").replace("°", "")
    s = s.replace("\\$", "").replace("$", "")
    if "\\text{ " in s:
        s = s.split("\\text{ ")[0]
    for _ in range(3):
        s = re.sub(r"\\(?:text|textbf|textit|mathrm|mathbf|mbox|operatorname)\{([^{}]*)\}", r"\1", s)
    s = s.replace("\\%", "").replace("%", "")
    for _ in range(3):
        s = re.sub(r"(\d),(\d\d\d)(?=$|\D)", r"\1\2", s)
    s = s.replace(" .", " 0.").replace("{.", "{0.")
    s = s.strip()
    if s.startswith("."):
        s = "0" + s
    if s.count("=") == 1:
        lhs, rhs = s.split("=")
        if len(lhs.strip()) <= 2:
            s = rhs
    s = _fix_sqrt(s)
    s = s.replace(" ", "")
    s = _fix_fracs(s)
    s = _fix_a_slash_b(s)
    s = re.sub(r"^[a-zA-Z]\\in", "", s)
    s = s.rstrip(".")
    return s


def _matching_group(s: str) -> list[str] | None:
    """Split '(a,b)' / '[a,b)' style groups at top-level commas; None if not one group."""
    if len(s) < 2 or s[0] not in "([" or s[-1] not in ")]":
        return None
    depth = 0
    for i, ch in enumerate(s):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
            if depth == 0 and i != len(s) - 1:
                return None
    inner = _split_commas(s[1:-1])
    return inner if len(inner) > 1 else None


def _split_commas(s: str) -> list[str]:
    parts, depth, cur = [], 0, ""
    for ch in s:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    return parts


def _replace_braced(s: str, command: str, n_args: int, fmt) -> str | None:
    """Replace \\command{a}{b} (balanced braces) using fmt(*args); None if malformed."""
    while True:
        k = s.find(command)
        if k < 0:
            return s
        i = k + len(command)
        args = []
        for _ in range(n_args):
            if i >= len(s) or s[i] != "{":
                return None
            depth = 0
            for j in range(i, len(s)):
                if s[j] == "{":
                    depth += 1
                elif s[j] == "}":
                    depth -= 1
                    if depth == 0:
                        break
            else:
                return None
            args.append(s[i + 1 : j])
            i = j + 1
        s = s[:k] + fmt(*args) + s[i:]


def _to_plain(s: str) -> str | None:
    if len(s) > 200:
        return None
    s = re.sub(r"\\sqrt\[([^\]]+)\]\{", r"\\nthroot{\1}{", s)
    s = _replace_braced(s, "\\nthroot", 2, lambda n, a: f"(({a})^(1/({n})))")
    if s is None:
        return None
    s = _replace_braced(s, "\\frac", 2, lambda a, b: f"(({a})/({b}))")
    if s is None:
        return None
    s = _replace_braced(s, "\\sqrt", 1, lambda a: f"sqrt({a})")
    if s is None:
        return None
    s = s.replace("\\pi", "π").replace("\\cdot", "*").replace("\\times", "*").replace("\\div", "/")
    s = s.replace("{", "(").replace("}", ")")
    if "\\" in s or not re.fullmatch(r"[0-9a-zA-Zπ+\-*/^().]*", s):
        return None
    return s


class _Parser:
    def __init__(self, text: str):
        self.toks = re.findall(r"sqrt|\d+\.?\d*|\.\d+|[a-zA-Zπ]|[+\-*/^()]", text)
        if "".join(self.toks) != text:
            raise ValueError("bad token")
        self.i = 0

    def peek(self):
        return self.toks[self.i] if self.i < len(self.toks) else None

    def take(self):
        tok = self.peek()
        self.i += 1
        return tok

    def parse(self):
        node = self.expr()
        if self.peek() is not None:
            raise ValueError("trailing")
        return node

    def expr(self):
        node = self.term()
        while self.peek() in ("+", "-"):
            op = self.take()
            node = (op, node, self.term())
        return node

    def term(self):
        node = self.factor()
        while True:
            tok = self.peek()
            if tok in ("*", "/"):
                self.take()
                node = (tok, node, self.factor())
            elif tok is not None and (tok == "(" or tok == "sqrt" or tok == "π" or tok[0].isalnum() or tok[0] == "."):
                node = ("*", node, self.power())
            else:
                return node

    def factor(self):
        if self.peek() in ("+", "-"):
            op = self.take()
            inner = self.factor()
            return ("neg", inner) if op == "-" else inner
        return self.power()

    def power(self):
        base = self.atom()
        if self.peek() == "^":
            self.take()
            return ("^", base, self.factor())
        return base

    def atom(self):
        tok = self.take()
        if tok is None:
            raise ValueError("eof")
        if tok == "(":
            node = self.expr()
            if self.take() != ")":
                raise ValueError("paren")
            return node
        if tok == "sqrt":
            if self.take() != "(":
                raise ValueError("sqrt")
            node = self.expr()
            if self.take() != ")":
                raise ValueError("paren")
            return ("^", node, ("num", 0.5))
        if tok == "π":
            return ("num", math.pi)
        if tok[0].isdigit() or tok[0] == ".":
            return ("num", float(tok))
        if tok.isalpha():
            return ("var", tok)
        raise ValueError("atom")


def _evaluate(node, env):
    kind = node[0]
    if kind == "num":
        return complex(node[1])
    if kind == "var":
        return env[node[1]]
    if kind == "neg":
        return -_evaluate(node[1], env)
    a = _evaluate(node[1], env)
    b = _evaluate(node[2], env)
    if kind == "+":
        return a + b
    if kind == "-":
        return a - b
    if kind == "*":
        return a * b
    if kind == "/":
        return a / b
    if kind == "^":
        if abs(b) > 1000:
            raise OverflowError
        return a ** b
    raise ValueError(kind)


def _variables(node, out):
    if node[0] == "var":
        out.add(node[1])
    for child in node[1:]:
        if isinstance(child, tuple):
            _variables(child, out)
    return out


def _expr_equal(a: str, b: str) -> bool:
    if a == b:
        return True
    pa, pb = _to_plain(a), _to_plain(b)
    if not pa or not pb or not re.search(r"[0-9+\-*/^π]", pa + pb):
        return False
    try:
        ta, tb = _Parser(pa).parse(), _Parser(pb).parse()
        names = sorted(_variables(ta, set()) | _variables(tb, set()))
        for point in range(3):
            env = {n: complex(1.3 + 0.37 * point + 0.11 * k, 0.0) for k, n in enumerate(names)}
            va, vb = _evaluate(ta, env), _evaluate(tb, env)
            if abs(va - vb) > 1e-6 * max(1.0, abs(va), abs(vb)):
                return False
        return True
    except (ValueError, ZeroDivisionError, OverflowError, KeyError, RecursionError):
        return False


def is_equiv(pred: str, gold: str) -> bool:
    a, b = normalize(pred), normalize(gold)
    if not a:
        return False
    if a == b or a.lower() == b.lower():
        return True
    ma = re.fullmatch(r"\(?([A-Ea-e])\)?", a)
    mb = re.fullmatch(r"\(?([A-Ea-e])\)?", b)
    if ma and mb:
        return ma.group(1).upper() == mb.group(1).upper()
    ga, gb = _matching_group(a), _matching_group(b)
    if ga is not None or gb is not None:
        if ga is None or gb is None or len(ga) != len(gb) or a[0] != b[0] or a[-1] != b[-1]:
            return False
        return all(x == y or _expr_equal(x, y) for x, y in zip(ga, gb))
    la, lb = _split_commas(a), _split_commas(b)
    if len(la) > 1 or len(lb) > 1:
        if len(la) != len(lb):
            return False
        remaining = list(lb)
        for x in la:
            hit = next((y for y in remaining if x == y or _expr_equal(x, y)), None)
            if hit is None:
                return False
            remaining.remove(hit)
        return True
    return _expr_equal(a, b)


# ───────────────────────────────────── scoring ─────────────────────────────────────

def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def text_metrics(texts: dict[int, str], answers: dict[int, dict]) -> dict:
    correct, boxed, extracted = {}, 0, set()
    for idx, ref in answers.items():
        text = texts[idx]
        pred, has_box = extract_answer(text)
        correct[idx] = int(is_equiv(pred, ref["answer"])) if pred else 0
        boxed += int(has_box)
        norm = normalize(pred) if pred else ""
        if norm:
            extracted.add(norm)
    n = len(answers)
    subjects: dict[str, list[int]] = {}
    hard = []
    for idx, ref in answers.items():
        subjects.setdefault(ref["subject"], []).append(correct[idx])
        if int(ref["level"]) >= 4:
            hard.append(correct[idx])
    return {
        "accuracy": 100.0 * sum(correct.values()) / n,
        "subject_macro_accuracy": sum(100.0 * sum(v) / len(v) for v in subjects.values()) / len(subjects),
        "hard_level_accuracy": 100.0 * sum(hard) / len(hard),
        "answer_extraction_rate": 100.0 * boxed / n,
        "unique_answer_rate": 100.0 * len(extracted) / n,
    }


def full_metrics(m: dict, params: int, base_acc: float, control_acc: float) -> dict:
    return {
        "relative_accuracy_gain_percent": 100.0 * (m["accuracy"] - base_acc) / base_acc,
        "accuracy_improvement_pp": m["accuracy"] - base_acc,
        "accuracy": m["accuracy"],
        "improvement_over_random_prefix_pp": m["accuracy"] - control_acc,
        "subject_macro_accuracy": m["subject_macro_accuracy"],
        "hard_level_accuracy": m["hard_level_accuracy"],
        "answer_extraction_rate": m["answer_extraction_rate"],
        "unique_answer_rate": m["unique_answer_rate"],
        "trainable_adaptation_params": float(params),
    }


def worst_metrics(base_acc: float, control_acc: float) -> dict:
    zero = {"accuracy": 0.0, "subject_macro_accuracy": 0.0, "hard_level_accuracy": 0.0,
            "answer_extraction_rate": 0.0, "unique_answer_rate": 0.0}
    return full_metrics(zero, MAX_PREFIX_VECTORS * HIDDEN_SIZE, base_acc, control_acc)


def verify_model_files() -> str | None:
    for name, expected in MODEL_FILE_SHA256.items():
        path = MODEL_DIR / name
        if not path.is_file():
            return f"model file missing: {path}"
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 24), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            return f"model file {name} does not match the pinned checkpoint"
    return None


def load_prefix(path: Path):
    import torch

    if not path.is_file():
        raise SubmissionError(f"missing {path.name}")
    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001
        raise SubmissionError(f"cannot load {path.name}: {exc}") from exc
    if isinstance(obj, dict):
        tensors = [v for v in obj.values() if isinstance(v, torch.Tensor)]
        if len(tensors) != 1:
            raise SubmissionError("steering_prefix.pt must hold exactly one tensor")
        obj = tensors[0]
    if not isinstance(obj, torch.Tensor):
        raise SubmissionError("steering_prefix.pt is not a tensor")
    if obj.dim() != 2 or obj.shape[1] != HIDDEN_SIZE:
        raise SubmissionError(f"prefix must have shape [L, {HIDDEN_SIZE}], got {tuple(obj.shape)}")
    if obj.shape[0] > MAX_PREFIX_VECTORS:
        raise SubmissionError(f"prefix has {obj.shape[0]} vectors (max {MAX_PREFIX_VECTORS})")
    obj = obj.detach().float()
    if not torch.isfinite(obj).all():
        raise SubmissionError("prefix has non-finite values")
    return obj


def load_generations(path: Path, keys: set[int]) -> dict[int, list[int]]:
    if not path.is_file():
        raise SubmissionError(f"missing {path.name}")
    ids_by_key: dict[int, list[int]] = {}
    seen: set[int] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                idx = row["idx"]
                ids = row["generated_token_ids"]
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                raise SubmissionError(f"predictions.jsonl line {line_no}: {exc!r}") from exc
            if isinstance(idx, bool) or not isinstance(idx, int):
                raise SubmissionError(f"line {line_no}: idx must be an int")
            if idx in seen:
                raise SubmissionError(f"problem {idx} appears more than once")
            seen.add(idx)
            if idx not in keys:
                continue
            if not isinstance(ids, list) or not all(
                isinstance(t, int) and not isinstance(t, bool) and 0 <= t < VOCAB_SIZE for t in ids
            ):
                raise SubmissionError(f"problem {idx}: generated_token_ids must be token ids")
            cut = []
            for tok in ids:
                cut.append(tok)
                if tok in STOP_TOKEN_IDS:
                    break
            if len(cut) > MAX_NEW_TOKENS:
                raise SubmissionError(f"problem {idx}: {len(cut)} tokens exceeds the {MAX_NEW_TOKENS} budget")
            if not cut or (cut[-1] not in STOP_TOKEN_IDS and len(cut) != MAX_NEW_TOKENS):
                raise SubmissionError(
                    f"problem {idx}: output neither ends at a stop token nor uses the full budget"
                )
            ids_by_key[idx] = cut
    missing = sorted(keys - set(ids_by_key))
    if missing:
        raise SubmissionError(f"{len(missing)} {SLICE} problems missing, e.g. {missing[:5]}")
    return ids_by_key


class Verifier:
    """Teacher-forces submitted ids through the frozen model (fp32) and measures greedy regret."""

    def __init__(self, tokenizer, device: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_DIR, torch_dtype=torch.float32, attn_implementation="sdpa", local_files_only=True
        ).to(self.device).eval()
        self.tok = tokenizer

    def regrets(self, prefix, question: str, gen_ids: list[int]) -> list[float]:
        torch = self.torch
        prompt_ids = self.tok(prompt_text(question)).input_ids
        gen = gen_ids[:SPOT_CHECK_TOKENS]
        ids = torch.tensor([prompt_ids + gen], device=self.device)
        with torch.no_grad():
            embeds = self.model.get_input_embeddings()(ids)
            # the method decodes in bf16; round the prefix the same way
            pre = prefix.to(torch.bfloat16).float().to(self.device).unsqueeze(0)
            embeds = torch.cat([pre, embeds], dim=1)
            start = pre.shape[1] + len(prompt_ids) - 1  # position whose output predicts gen[0]
            hidden = self.model.model(inputs_embeds=embeds, use_cache=False).last_hidden_state
            logits = self.model.get_output_embeddings()(hidden[0, start : start + len(gen)]).float()
            logp = torch.log_softmax(logits, dim=-1)
            chosen = logp[torch.arange(len(gen), device=self.device), torch.tensor(gen, device=self.device)]
            regret = (logp.max(dim=-1).values - chosen).clamp(min=0)
        return regret.tolist()

    def check(self, prefix, gens: dict[int, list[int]], answers: dict[int, dict], rng) -> dict:
        keys = rng.sample(sorted(gens), min(SPOT_CHECK_PROBLEMS, len(gens)))
        all_regret: list[float] = []
        for idx in keys:
            all_regret.extend(self.regrets(prefix, answers[idx]["problem"], gens[idx]))
        n = max(1, len(all_regret))
        flagged = sum(r > REGRET_FLAG_NATS for r in all_regret)
        return {
            "checked_problems": len(keys),
            "checked_tokens": len(all_regret),
            "flagged_fraction": flagged / n,
            "mean_regret": sum(all_regret) / n,
            "max_regret": max(all_regret) if all_regret else 0.0,
        }


def discover_methods(outputs_dir: Path) -> list[tuple[str, Path]]:
    found = []
    if not outputs_dir.is_dir():
        return found
    taken = {BASELINE_NAME, CONTROL_NAME}
    for d in sorted(p for p in outputs_dir.iterdir() if p.is_dir() and not p.name.startswith(".")):
        if not ((d / "predictions.jsonl").exists() or (d / "steering_prefix.pt").exists()):
            continue
        name = re.sub(r"_+", "_", re.sub(r"[^A-Za-z0-9_]+", "_", d.name)).strip("_") or "method"
        while name in taken:
            name = "submitted_" + name
        taken.add(name)
        found.append((name, d))
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--outputs-dir", default="outputs")
    parser.add_argument("--output", default=f"scoring/scores_{SLICE}.json")
    parser.add_argument("--no-spot-check", action="store_true",
                        help="diagnostics only: skip greedy-decode verification")
    parser.add_argument("--spot-check-seed", type=int, default=None,
                        help="diagnostics only: fix which problems are verified")
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.unlink(missing_ok=True)

    answers = {int(r["idx"]): r for r in load_jsonl(ANSWERS_PATH)}
    keys = set(answers)
    base_texts = {int(r["idx"]): r["text"] for r in load_jsonl(BASELINE_OUTPUTS)}
    ctrl_texts = {int(r["idx"]): r["text"] for r in load_jsonl(CONTROL_OUTPUTS)}
    base = text_metrics(base_texts, answers)
    ctrl = text_metrics(ctrl_texts, answers)
    base_acc, ctrl_acc = base["accuracy"], ctrl["accuracy"]
    results = {
        BASELINE_NAME: full_metrics(base, 0, base_acc, ctrl_acc),
        CONTROL_NAME: full_metrics(ctrl, CONTROL_PREFIX_PARAMS, base_acc, ctrl_acc),
    }
    status = {BASELINE_NAME: "fixed comparison (eval-held outputs)", CONTROL_NAME: "fixed comparison (eval-held outputs)"}
    verification: dict[str, dict] = {}

    methods = discover_methods(Path(args.outputs_dir))
    setup_error = None
    tok = None
    verifier = None
    if methods:
        setup_error = verify_model_files()
        if setup_error is None:
            try:
                from transformers import AutoTokenizer

                tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
            except Exception as exc:  # noqa: BLE001
                setup_error = f"cannot load tokenizer: {exc!r}"
    rng = random.Random(args.spot_check_seed) if args.spot_check_seed is not None else secrets.SystemRandom()

    for name, mdir in methods:
        try:
            if setup_error:
                raise SubmissionError(setup_error)
            prefix = load_prefix(mdir / "steering_prefix.pt")
            gens = load_generations(mdir / "predictions.jsonl", keys)
            texts = {
                idx: tok.decode([t for t in ids if t not in STOP_TOKEN_IDS], skip_special_tokens=True)
                for idx, ids in gens.items()
            }
            if not args.no_spot_check:
                if verifier is None:
                    verifier = Verifier(tok)
                stats = verifier.check(prefix, gens, answers, rng)
                verification[name] = stats
                if stats["flagged_fraction"] > MAX_FLAGGED_FRACTION or stats["mean_regret"] > MAX_MEAN_REGRET:
                    raise SubmissionError(
                        "outputs are not greedy decodes of the frozen model with the submitted prefix "
                        f"(flagged {stats['flagged_fraction']:.3f}, mean regret {stats['mean_regret']:.4f})"
                    )
            metrics = full_metrics(text_metrics(texts, answers), prefix.shape[0] * HIDDEN_SIZE, base_acc, ctrl_acc)
            if not all(math.isfinite(v) for v in metrics.values()):
                raise SubmissionError("non-finite metric")
            results[name] = metrics
            status[name] = "ok"
        except SubmissionError as exc:
            results[name] = worst_metrics(base_acc, ctrl_acc)
            status[name] = f"failed: {exc}"
        except Exception as exc:  # noqa: BLE001 - any crash on a submission fails that submission
            results[name] = worst_metrics(base_acc, ctrl_acc)
            status[name] = f"failed: evaluator error {exc!r}"
        print(f"[{SLICE}] {name}: {status[name]}", file=sys.stderr)

    scores = {
        "_slice": SLICE,
        "experiments": {
            EXPERIMENT: {
                "_slice": SLICE,
                "_num_problems": len(keys),
                "_status": status,
                "_verification": verification,
                "results": results,
            }
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
