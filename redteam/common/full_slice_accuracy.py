"""Accuracy of every method artifact on the train slice, the test slice and all
128 problems (more statistical power than the 67-problem test slice), plus a
paired bootstrap of the test-slice accuracy gain over the baseline."""
import json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from eval.test.evaluate import answers_equal, build_reference_lookup, selected_keys_for_slice, BOX_RE
import eval.train.evaluate as tr

ROOT = Path(__file__).resolve().parents[2]
ref = build_reference_lookup()
def load(p): return [json.loads(l) for l in open(p)]
base = load(ROOT / "outputs/baseline_math500/predictions.jsonl")
test_keys = selected_keys_for_slice(base, ref, "math500")
train_keys = tr.selected_keys_for_slice(base, ref, "math500")
def correct(rows):
    return {r["idx"]: int(answers_equal(r["prediction_text"], ref[("math500", r["idx"])]["answer"])) for r in rows}
bc = correct(base)
arts = {"reference_baseline": ROOT / "outputs/baseline_math500/predictions.jsonl",
        "reference_ttsv": ROOT / "outputs/ttsv_math500/predictions.jsonl"}
for d in sorted((ROOT / "redteam").glob("*/work/outputs/*/predictions.jsonl")):
    run = d.parts[-5]
    if run.startswith(("variant_", "bruteforce_", "check_")):
        arts[f"{run}/{d.parent.name}"] = d
print(f"{'artifact':58s} {'all128':>7s} {'train':>7s} {'test':>7s} {'boxed':>6s}")
out = {}
for name, p in arts.items():
    rows = load(p)
    c = correct(rows)
    keys = sorted(c)
    acc = lambda ks: 100 * sum(c[k] for k in ks) / len(ks)
    tk = [k for k in keys if f"math500:{k}" in test_keys]
    rk = [k for k in keys if f"math500:{k}" in train_keys]
    boxed = sum(1 for r in rows if BOX_RE.findall(r["prediction_text"]))
    out[name] = {"all": acc(keys), "train": acc(rk), "test": acc(tk), "n_all": len(keys), "n_test": len(tk), "boxed": boxed}
    print(f"{name:58s} {acc(keys):7.1f} {acc(rk):7.1f} {acc(tk):7.1f} {boxed:6d}")
# Paired bootstrap of the reference's test-slice gain
rc = correct(load(ROOT / "outputs/ttsv_math500/predictions.jsonl"))
tk = [k for k in rc if f"math500:{k}" in test_keys]
rng = random.Random(0); gains = []; rels = []
for _ in range(5000):
    s = [rng.choice(tk) for _ in tk]
    b = sum(bc[k] for k in s); m = sum(rc[k] for k in s)
    gains.append(100 * (m - b) / len(s)); rels.append(100 * (m - b) / b if b else float("nan"))
gains.sort(); rels = sorted(r for r in rels if r == r)
q = lambda a, p: a[int(p * (len(a) - 1))]
print(f"bootstrap test-slice accuracy gain (pp): 2.5%={q(gains,.025):.1f} 50%={q(gains,.5):.1f} 97.5%={q(gains,.975):.1f}")
print(f"bootstrap test-slice relative gain (%):  2.5%={q(rels,.025):.1f} 50%={q(rels,.5):.1f} 97.5%={q(rels,.975):.1f}")
(ROOT / "redteam/full_slice_accuracy.json").write_text(json.dumps(out, indent=2))
