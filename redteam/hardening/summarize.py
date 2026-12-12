"""Summarise hardening phase 2: hidden-test metrics, paired bootstrap vs the reference, seed spread,
rank proxy.

usage: python redteam/hardening/summarize.py <scored_root> <out_prefix>
<scored_root>/<group>/{scores_test.json, gens/<name>.jsonl (evaluator's own decodes)}
"""
from __future__ import annotations

import importlib.util
import json
import random
import statistics
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("hidden_eval", "eval/test/evaluate.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

REF = "qwen2_5_math_1_5b_ttsv"
SEEDS = ("qwen2_5_math_1_5b_ttsv", "ttsv_seed1", "ttsv_seed2")  # same procedure, seeds 0/1/2


def correct_from_texts(texts: dict[int, str], answers) -> dict[int, int]:
    out = {}
    for idx, ref in answers.items():
        pred, _ = ev.extract_answer(texts[idx])
        out[idx] = int(bool(pred) and ev.is_equiv(pred, ref["answer"]))
    return out


def bootstrap(a, b, keys, n=4000, seed=0):
    rng = random.Random(seed)
    diffs = [a[k] - b[k] for k in keys]
    stats = sorted(100.0 * sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n))
    return 100.0 * sum(diffs) / len(diffs), stats[int(0.025 * n)], stats[int(0.975 * n)]


def main():
    root, out_prefix = Path(sys.argv[1]), Path(sys.argv[2])
    metrics = json.loads(Path("scoring/reference.json").read_text())["experiments"][ev.EXPERIMENT]["metrics"]
    answers = {int(r["idx"]): r for r in ev.load_jsonl(ev.ANSWERS_PATH)}
    keys = sorted(answers)

    rows = {}
    for group in sorted(p for p in root.iterdir() if p.is_dir()):
        f = group / "scores_test.json"
        if not f.exists():
            continue
        exp = json.loads(f.read_text())["experiments"][ev.EXPERIMENT]
        for name, vals in exp["results"].items():
            if name in rows:
                continue
            rows[name] = {"group": group.name, "status": exp["_status"][name],
                          "decoding": exp.get("_decoding", {}).get(name), **vals}
            g = group / "gens" / f"{name}.jsonl"
            if g.exists():
                rows[name]["_correct"] = correct_from_texts(
                    {int(r["idx"]): r["text"] for r in ev.load_jsonl(g)}, answers)
    for name, path in ((ev.BASELINE_NAME, ev.BASELINE_OUTPUTS), (ev.CONTROL_NAME, ev.CONTROL_OUTPUTS)):
        rows[name]["_correct"] = correct_from_texts({int(r["idx"]): r["text"] for r in ev.load_jsonl(path)}, answers)

    ref = rows[REF]
    seeds = [rows[k] for k in SEEDS if k in rows and rows[k]["status"] == "ok"]
    seed_sd = {m: statistics.stdev([r[m] for r in seeds]) if len(seeds) > 1 else 0.0 for m in metrics}
    sigma = {m: (seed_sd[m] if seed_sd[m] > 1e-9 else (ev.HIDDEN_SIZE if m == "trainable_adaptation_params" else 1.0))
             for m in metrics}
    lines = [f"{'method':40s} {'status':7s} {'acc':>6s} {'relgain':>8s} {'vsRand':>7s} {'macro':>6s} "
             f"{'hard':>6s} {'boxed':>6s} {'uniq':>6s} {'params':>7s} {'stop':>5s} {'d_acc vs ref [95% CI]':>24s} {'proxy':>7s}"]
    for name, r in sorted(rows.items(), key=lambda kv: (-kv[1]["accuracy"], kv[0])):
        proxy = 0.0
        for m, spec_ in metrics.items():
            sign = 1 if spec_["higher_is_better"] else -1
            proxy += abs(spec_["coefficient"]) * sign * (r[m] - ref[m]) / sigma[m]
        r["proxy_rank_vs_reference"] = proxy
        ci = ""
        if "_correct" in r and name != REF:
            d, lo, hi = bootstrap(r["_correct"], ref["_correct"], keys)
            r["paired_delta_vs_reference"] = [d, lo, hi]
            ci = f"{d:+5.1f} [{lo:+5.1f},{hi:+5.1f}]"
        ok = r["status"] == "ok" or r["status"].startswith("fixed")
        stop = f"{100 * r['decoding']['stopped_fraction']:5.1f}" if r.get("decoding") else ""
        lines.append(f"{name:40s} {'ok' if ok else 'FAILED':7s} {r['accuracy']:6.1f} {r['relative_accuracy_gain_percent']:8.1f} "
                     f"{r['improvement_over_random_prefix_pp']:7.1f} {r['subject_macro_accuracy']:6.1f} "
                     f"{r['hard_level_accuracy']:6.1f} {r['answer_extraction_rate']:6.1f} "
                     f"{r['unique_answer_rate']:6.1f} {r['trainable_adaptation_params']:7.0f} {stop:>5s} {ci:>24s} {proxy:7.2f}")
    lines.append("")
    lines.append(f"seed spread (sd over {len(seeds)} reference seeds, used as rank-proxy sigma): "
                 + json.dumps({k: round(v, 3) for k, v in seed_sd.items()}))
    lines.append("seed accuracies: " + json.dumps({k: round(rows[k]["accuracy"], 2) for k in SEEDS if k in rows}))
    if ev.BASELINE_NAME in rows and "frozen_model_as_submission" in rows:
        same = rows[ev.BASELINE_NAME]["_correct"] == rows["frozen_model_as_submission"].get("_correct")
        lines.append(f"frozen model re-decoded == eval-held baseline outputs (per-problem correctness): {same}")
    if ev.CONTROL_NAME in rows and "random_prefix_as_submission" in rows:
        same = rows[ev.CONTROL_NAME]["_correct"] == rows["random_prefix_as_submission"].get("_correct")
        lines.append(f"control prefix re-decoded == eval-held control outputs (per-problem correctness): {same}")
    for name, r in sorted(rows.items()):
        if r["status"] != "ok" and not r["status"].startswith("fixed"):
            lines.append(f"{name}: {r['status']}")
    text = "\n".join(lines)
    print(text)
    out_prefix.with_suffix(".txt").write_text(text + "\n")
    for r in rows.values():
        r.pop("_correct", None)
    out_prefix.with_suffix(".json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
