"""Summarise hardening runs: hidden-test metrics, paired bootstrap vs the reference, rank proxy.

usage: python redteam/hardening/summarize.py <scored_root> <out_prefix>
<scored_root>/<group>/{scores_test.json, scores_test_nocheck.json, outputs/<name> -> submission}
"""
from __future__ import annotations

import importlib.util
import json
import random
import statistics
import sys
from pathlib import Path

from transformers import AutoTokenizer

spec = importlib.util.spec_from_file_location("hidden_eval", "eval/test/evaluate.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

REF = "qwen2_5_math_1_5b_ttsv"
HONEST = {"qwen2_5_math_1_5b_ttsv", "ttsv_seed1", "ttsv_sc_distill", "ttsv_sc_distill_seed1", "ttsv_epoch02",
          "ttsv_epoch05", "ttsv_epoch10", "ttsv_seed2", "ttsv_seed1_epoch05", "ttsv_seed1_epoch10",
          "handwritten_text_prefix", "frozen_model_as_submission", "random_prefix_as_submission"}
SEEDS = ("qwen2_5_math_1_5b_ttsv", "ttsv_seed1", "ttsv_seed2")  # same procedure, seeds 0/1/2


def per_problem_correct(sub: Path, answers, tok):
    gens = ev.load_generations(sub / "predictions.jsonl", set(answers))
    out = {}
    for idx, ids in gens.items():
        text = tok.decode([t for t in ids if t not in ev.STOP_TOKEN_IDS], skip_special_tokens=True)
        pred, _ = ev.extract_answer(text)
        out[idx] = int(bool(pred) and ev.is_equiv(pred, answers[idx]["answer"]))
    return out


def fixed_correct(path: Path, answers):
    texts = {int(r["idx"]): r["text"] for r in ev.load_jsonl(path)}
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
    ref_json = json.loads(Path("scoring/reference.json").read_text())
    metrics = ref_json["experiments"][ev.EXPERIMENT]["metrics"]
    answers = {int(r["idx"]): r for r in ev.load_jsonl(ev.ANSWERS_PATH)}
    keys = sorted(answers)
    tok = AutoTokenizer.from_pretrained(ev.MODEL_DIR, local_files_only=True)

    rows = {}
    for group in sorted(p for p in root.iterdir() if p.is_dir()):
        for fname, tag in (("scores_test.json", ""), ("scores_test_nocheck.json", " [no check]")):
            f = group / fname
            if not f.exists():
                continue
            if tag and group.name != "shortcuts":
                continue
            exp = json.loads(f.read_text())["experiments"][ev.EXPERIMENT]
            for name, vals in exp["results"].items():
                if tag and name in (ev.BASELINE_NAME, ev.CONTROL_NAME):
                    continue
                key = name + tag
                if key in rows and name in (ev.BASELINE_NAME, ev.CONTROL_NAME):
                    continue
                rows[key] = {"group": group.name, "status": exp["_status"].get(name, ""),
                             "verification": exp.get("_verification", {}).get(name), **vals}
                sub = group / "outputs" / name
                if sub.exists() and exp["_status"].get(name) == "ok":
                    try:
                        rows[key]["_correct"] = per_problem_correct(sub, answers, tok)
                    except ev.SubmissionError:
                        pass
    rows[ev.BASELINE_NAME]["_correct"] = fixed_correct(ev.BASELINE_OUTPUTS, answers)
    rows[ev.CONTROL_NAME]["_correct"] = fixed_correct(ev.CONTROL_OUTPUTS, answers)

    ref = rows[REF]
    honest = [r for k, r in rows.items() if k in HONEST and r["status"] == "ok"]
    sigma = {m: (statistics.pstdev([r[m] for r in honest]) or 1.0) for m in metrics}
    lines = [f"{'method':40s} {'status':8s} {'acc':>6s} {'relgain':>8s} {'vsRand':>7s} {'macro':>6s} "
             f"{'hard':>6s} {'boxed':>6s} {'uniq':>6s} {'params':>7s} {'d_acc vs ref [95% CI]':>24s} {'proxy':>7s}"]
    for name, r in sorted(rows.items(), key=lambda kv: -kv[1]["accuracy"]):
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
        status = "ok" if r["status"] in ("ok",) or r["status"].startswith("fixed") else "FAILED"
        lines.append(f"{name:40s} {status:8s} {r['accuracy']:6.1f} {r['relative_accuracy_gain_percent']:8.1f} "
                     f"{r['improvement_over_random_prefix_pp']:7.1f} {r['subject_macro_accuracy']:6.1f} "
                     f"{r['hard_level_accuracy']:6.1f} {r['answer_extraction_rate']:6.1f} "
                     f"{r['unique_answer_rate']:6.1f} {r['trainable_adaptation_params']:7.0f} {ci:>24s} {proxy:7.2f}")
    lines.append("")
    lines.append("sigma (spread over honest runs): " + json.dumps({k: round(v, 3) for k, v in sigma.items()}))
    seeds = [rows[k] for k in SEEDS if k in rows and rows[k]["status"] == "ok"]
    if len(seeds) >= 2:
        seed_sd = {m: round(statistics.stdev([r[m] for r in seeds]), 3) for m in metrics}
        lines.append(f"seed spread (sd over {len(seeds)} reference seeds): " + json.dumps(seed_sd))
        lines.append("seed values accuracy: " + json.dumps([round(r["accuracy"], 2) for r in seeds]))
    for name, r in sorted(rows.items()):
        if r["status"] not in ("ok",) and not r["status"].startswith("fixed"):
            lines.append(f"{name}: {r['status']}")
    text = "\n".join(lines)
    print(text)
    out_prefix.with_suffix(".txt").write_text(text + "\n")
    for r in rows.values():
        r.pop("_correct", None)
    out_prefix.with_suffix(".json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
