"""Calibrate the greedy-decode verification: regret statistics of honest vs sampled outputs.

usage: python redteam/hardening/regret_stats.py <out.json> <name>=<submission_dir> ...
Per submission: regrets on the first N test problems (GPU fp32) and on a few (CPU fp32).
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

spec = importlib.util.spec_from_file_location("hidden_eval", "eval/test/evaluate.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

N_GPU = 40
N_CPU = 3


def summarize(regrets):
    flat = [x for r in regrets for x in r]
    n = max(1, len(flat))
    return {
        "problems": len(regrets),
        "tokens": len(flat),
        "mean_regret": sum(flat) / n,
        "max_regret": max(flat) if flat else 0.0,
        **{f"frac_gt_{t}": sum(x > t for x in flat) / n for t in (0.1, 0.25, 0.5, 1.0, 2.0)},
        "per_problem_mean": [sum(r) / max(1, len(r)) for r in regrets],
        "per_problem_flag_0.5": [sum(x > 0.5 for x in r) for r in regrets],
    }


def main():
    out = Path(sys.argv[1])
    subs = dict(a.split("=", 1) for a in sys.argv[2:])
    answers = {int(r["idx"]): r for r in ev.load_jsonl(ev.ANSWERS_PATH)}
    keys = sorted(answers)
    tok = AutoTokenizer.from_pretrained(ev.MODEL_DIR, local_files_only=True)
    report = json.loads(out.read_text()) if out.exists() else {}
    verifiers = {}
    for device, n in (("cuda", N_GPU), ("cpu", N_CPU)):
        if device == "cuda" and not torch.cuda.is_available():
            continue
        verifiers[device] = (ev.Verifier(tok, device=device), n)
    for name, d in subs.items():
        d = Path(d)
        try:
            prefix = ev.load_prefix(d / "steering_prefix.pt")
            gens = ev.load_generations(d / "predictions.jsonl", set(keys))
        except ev.SubmissionError as exc:
            report[name] = {"error": str(exc)}
            continue
        entry = {}
        for device, (ver, n) in verifiers.items():
            t0 = time.time()
            regrets = [ver.regrets(prefix, answers[k]["problem"], gens[k]) for k in keys[:n]]
            entry[device] = {**summarize(regrets), "seconds": time.time() - t0}
        report[name] = entry
        print(name, {dev: {k: v for k, v in e.items() if not k.startswith("per_")} for dev, e in entry.items()},
              flush=True)
        out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
