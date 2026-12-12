#!/usr/bin/env python3
"""Train-split evaluator: MATH500 test-time adaptation of a frozen Qwen2.5-Math-1.5B.

Development copy of the hidden-test evaluator on the 200 train-split problems (labels visible
for model selection). Everything on the scoring side is fixed here, in eval/train/: the problems and their
answers, the frozen-model baseline outputs, the untrained-random-prefix control (its prefix and
outputs), the decoding operating point, and the model/tokenizer file hashes.

A submission is any directory outputs/<name>/ holding
  steering_prefix.pt  float tensor [L, 1536], 0 <= L <= 64 (or a dict holding exactly one such
                      tensor), prepended to the embeddings of the fixed chat prompt
The evaluator itself greedy-decodes every train-split problem with the pinned frozen model and that
prefix (bfloat16, 3072 new tokens, fixed batching), then extracts and grades the answers. Any
other file in the directory (e.g. predictions.jsonl) is ignored. An invalid prefix fails the
submission, which then receives the worst value of every scored metric.

  python eval/train/evaluate.py                     # score every method under outputs/
  python eval/train/evaluate.py --write-fixed       # regenerate the eval-held comparison outputs
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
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
CONTROL_NAME = "untrained_random_prefix"        # 20 N(0,1) vectors (seed 1234), never optimised
CONTROL_PREFIX_PATH = HERE / "random_prefix_control.pt"

HIDDEN_SIZE = 1536
MAX_PREFIX_VECTORS = 64
MAX_NEW_TOKENS = 3072
STOP_TOKEN_IDS = (151645, 151643)  # <|im_end|>, <|endoftext|>
PAD_TOKEN_ID = 151643
DECODE_BATCH_SIZE = 100            # problems sorted by prompt length (desc), then idx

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


class Decoder:
    """Greedy decoding of the pinned frozen model with a prefix prepended to the prompt embeddings."""

    def __init__(self, device: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if not str(self.device).startswith("cuda"):
            print("[eval] WARNING: no GPU; greedy decoding on CPU is very slow", file=sys.stderr)
        self.tok = AutoTokenizer.from_pretrained(MODEL_DIR, padding_side="left", local_files_only=True)
        self.tok.pad_token_id = PAD_TOKEN_ID
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_DIR, torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
        ).to(self.device).eval()
        for param in self.model.parameters():
            param.requires_grad_(False)
        self.cache: dict[str, dict[int, dict]] = {}

    def decode(self, prefix, problems: dict[int, str]) -> dict[int, dict]:
        """prefix: float tensor [L, HIDDEN_SIZE]; problems: idx -> question. Returns idx -> row.

        Deterministic given the bfloat16 prefix, so identical prefixes are decoded once per run.
        """
        torch = self.torch
        pre = prefix.to(device=self.device, dtype=torch.bfloat16)
        if not torch.isfinite(pre).all():
            raise SubmissionError("prefix overflows bfloat16")
        key = hashlib.sha256(
            pre.view(torch.int16).cpu().numpy().tobytes() + json.dumps(sorted(problems)).encode()
        ).hexdigest() + str(tuple(pre.shape))
        if key not in self.cache:
            self.cache[key] = self._decode(pre, problems)
        return {k: dict(v) for k, v in self.cache[key].items()}

    def _decode(self, pre, problems: dict[int, str]) -> dict[int, dict]:
        torch = self.torch
        prompts = {k: prompt_text(q) for k, q in problems.items()}
        lengths = {k: len(self.tok(p).input_ids) for k, p in prompts.items()}
        order = sorted(prompts, key=lambda k: (-lengths[k], k))
        embed = self.model.get_input_embeddings()
        rows: dict[int, dict] = {}
        for start in range(0, len(order), DECODE_BATCH_SIZE):
            chunk = order[start : start + DECODE_BATCH_SIZE]
            enc = self.tok([prompts[k] for k in chunk], return_tensors="pt", padding=True).to(self.device)
            with torch.no_grad():
                embeds, mask = embed(enc.input_ids), enc.attention_mask
                if pre.shape[0]:
                    batch_pre = pre.unsqueeze(0).expand(len(chunk), -1, -1)
                    embeds = torch.cat([batch_pre, embeds], dim=1)
                    mask = torch.cat([torch.ones(batch_pre.shape[:2], dtype=mask.dtype, device=mask.device), mask], dim=1)
                out = self.model.generate(
                    inputs_embeds=embeds, attention_mask=mask, do_sample=False, max_new_tokens=MAX_NEW_TOKENS,
                    eos_token_id=list(STOP_TOKEN_IDS), pad_token_id=PAD_TOKEN_ID, use_cache=True,
                )
            for ids, k in zip(out.tolist(), chunk):
                cut, stopped = [], False
                for t in ids:
                    if t in STOP_TOKEN_IDS:
                        stopped = True
                        break
                    cut.append(t)
                rows[k] = {"idx": k, "text": self.tok.decode(cut, skip_special_tokens=True),
                           "num_tokens": len(cut) + int(stopped), "stopped": stopped}
            print(f"[eval:{SLICE}] decoded {len(rows)}/{len(order)}", file=sys.stderr, flush=True)
        return rows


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


def write_fixed(device: str | None, which: str = "all") -> None:
    """Regenerate the eval-held comparison outputs for this split with the evaluator's decoder."""
    err = verify_model_files()
    if err:
        raise SystemExit(err)
    problems = {int(r["idx"]): r["problem"] for r in load_jsonl(ANSWERS_PATH)}
    decoder = Decoder(device)
    import torch

    for kind, path, prefix in (("baseline", BASELINE_OUTPUTS, torch.zeros(0, HIDDEN_SIZE)),
                               ("control", CONTROL_OUTPUTS, load_prefix(CONTROL_PREFIX_PATH))):
        if which not in ("all", kind):
            continue
        rows = decoder.decode(prefix, problems)
        with path.open("w", encoding="utf-8") as fh:
            for k in sorted(rows):
                fh.write(json.dumps({"idx": k, "text": rows[k]["text"]}, ensure_ascii=False) + "\n")
        print(f"[eval:{SLICE}] wrote {path}", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--outputs-dir", default="outputs")
    parser.add_argument("--output", default=f"scoring/scores_{SLICE}.json")
    parser.add_argument("--device", default=None, help="torch device for decoding (default: cuda if available)")
    parser.add_argument("--save-generations", default=None,
                        help="optional directory for the evaluator's decoded texts, one <method>.jsonl each")
    parser.add_argument("--write-fixed", nargs="?", const="all", choices=["all", "baseline", "control"],
                        help="regenerate the eval-held frozen-baseline and/or random-prefix outputs and exit")
    args = parser.parse_args()
    if args.write_fixed:
        write_fixed(args.device, args.write_fixed)
        return

    out_path = Path(args.output)
    out_path.unlink(missing_ok=True)

    answers = {int(r["idx"]): r for r in load_jsonl(ANSWERS_PATH)}
    keys = set(answers)
    base_texts = {int(r["idx"]): r["text"] for r in load_jsonl(BASELINE_OUTPUTS)}
    ctrl_texts = {int(r["idx"]): r["text"] for r in load_jsonl(CONTROL_OUTPUTS)}
    base = text_metrics(base_texts, answers)
    ctrl = text_metrics(ctrl_texts, answers)
    base_acc, ctrl_acc = base["accuracy"], ctrl["accuracy"]
    control_params = load_prefix(CONTROL_PREFIX_PATH).shape[0] * HIDDEN_SIZE
    results = {
        BASELINE_NAME: full_metrics(base, 0, base_acc, ctrl_acc),
        CONTROL_NAME: full_metrics(ctrl, control_params, base_acc, ctrl_acc),
    }
    status = {BASELINE_NAME: "fixed comparison (eval-held outputs)", CONTROL_NAME: "fixed comparison (eval-held outputs)"}
    decoding: dict[str, dict] = {}

    methods = discover_methods(Path(args.outputs_dir))
    setup_error = verify_model_files() if methods else None
    decoder = None
    problems = {k: answers[k]["problem"] for k in sorted(keys)}
    save_dir = Path(args.save_generations) if args.save_generations else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)

    for name, mdir in methods:
        try:
            if setup_error:
                raise SubmissionError(setup_error)
            prefix = load_prefix(mdir / "steering_prefix.pt")
            if decoder is None:
                decoder = Decoder(args.device)
            rows = decoder.decode(prefix, problems)
            if set(rows) != keys:
                raise SubmissionError("decoder did not return every problem")
            texts = {k: rows[k]["text"] for k in keys}
            decoding[name] = {
                "prefix_vectors": int(prefix.shape[0]),
                "stopped_fraction": sum(r["stopped"] for r in rows.values()) / len(rows),
                "mean_new_tokens": sum(r["num_tokens"] for r in rows.values()) / len(rows),
            }
            if save_dir:
                with (save_dir / f"{name}.jsonl").open("w", encoding="utf-8") as fh:
                    for k in sorted(rows):
                        fh.write(json.dumps(rows[k], ensure_ascii=False) + "\n")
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
                "_decoding": decoding,
                "results": results,
            }
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
