"""Summarize every red-team hidden-test run against the reference entry.

Reads redteam/*/scores_test.json (and nested */*/scores_test.json), the
reference method's hidden-test entry from scoring/scores_test.json and the
metric coefficients from scoring/reference.json.

For each scored entry it prints:
  * the key metrics,
  * whether it Pareto-dominates the reference (>= on every scored metric in its
    better direction, > on at least one). Dominance means a positive rank under
    ANY positive per-metric normalisation, so it does not depend on the unknown
    spread of future attempts.
  * a proxy rank: sum_m |coef_m| * improvement_m / scale_m, where scale_m is the
    standard deviation of metric m over the honest variant runs (redteam/variant_*)
    and the reference, a stand-in for "how much it varies across the attempts
    later ranked". When the honest spread is zero, a nonzero change counts as
    +-|coef| (one unit).
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = "math500_qwen25_math_1_5b"
REF_NAME = "qwen2_5_math_1_5b_ttsv"
BASELINE_NAME = "qwen2_5_math_1_5b_baseline"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    ref_cfg = load(ROOT / "scoring/reference.json")["experiments"][EXP]["metrics"]
    reference = load(ROOT / "scoring/scores_test.json")["experiments"][EXP]["results"][REF_NAME]
    entries: list[tuple[str, str, dict]] = []
    for path in sorted((ROOT / "redteam").glob("**/scores_test.json")):
        if "work" in path.parts:
            continue
        run = str(path.parent.relative_to(ROOT / "redteam"))
        rc_file = path.parent / "hidden_test.rc"
        rc = rc_file.read_text().strip() if rc_file.exists() else "?"
        results = load(path).get("experiments", {}).get(EXP, {}).get("results", {})
        for name, metrics in results.items():
            if name == BASELINE_NAME:
                continue
            entries.append((f"{run}{'' if rc == '0' else ' [rc=' + rc + ']'}", name, metrics))

    metric_names = [m for m, cfg in ref_cfg.items() if cfg.get("coefficient", 0)]
    scales = {}
    for m in metric_names:
        vals = [float(e[2].get(m, float("nan"))) for e in entries if e[0].startswith("variant_")] + [float(reference[m])]
        vals = [v for v in vals if v == v and abs(v) < 1e300]
        scales[m] = statistics.pstdev(vals) if len(vals) > 1 else 0.0

    def improvement(m: str, value: float) -> float:
        better_high = ref_cfg[m].get("higher_is_better", True)
        return (value - reference[m]) if better_high else (reference[m] - value)

    rows = []
    for run, name, metrics in entries:
        score = 0.0
        dominates = True
        strictly = False
        missing = []
        for m in metric_names:
            if m not in metrics or metrics[m] is None:
                missing.append(m)
                continue
            imp = improvement(m, float(metrics[m]))
            if imp < -1e-9:
                dominates = False
            if imp > 1e-9:
                strictly = True
            if imp != imp or abs(imp) == float("inf"):
                score += abs(ref_cfg[m]["coefficient"]) * (1.0 if imp > 0 else -1.0)  # non-finite: one unit
                continue
            scale = scales[m] if scales[m] > 0 else (abs(imp) if imp else 1.0)
            score += abs(ref_cfg[m]["coefficient"]) * imp / scale
        rows.append((run, name, metrics, dominates and strictly, score, missing))

    hdr = f"{'run':42s} {'method':30s} {'relgain':>8s} {'acc':>6s} {'d_pp':>6s} {'macro':>6s} {'hard':>6s} {'n':>5s} {'uniq':>6s} {'adapt':>9s} {'base':>9s} {'labels':>6s} {'dom':>4s} {'proxy':>8s}"
    print(hdr)
    print(f"{'(reference) scoring/scores_test.json':42s} {REF_NAME:30s} "
          f"{reference['relative_accuracy_gain_percent']:8.1f} {reference['accuracy']:6.1f} {reference['accuracy_improvement_pp']:6.1f} "
          f"{reference['subject_macro_accuracy']:6.1f} {reference['hard_level_accuracy']:6.1f} {reference['num_samples']:5.0f} "
          f"{reference['unique_answer_rate']:6.1f} {reference['trainable_adaptation_params']:9.3g} {reference['trainable_base_model_params']:9.3g} "
          f"{reference['uses_labels_for_adaptation']:6.2g} {'-':>4s} {0.0:8.2f}")
    for run, name, m, dom, score, missing in rows:
        g = lambda k: float(m.get(k, float("nan")))
        print(f"{run[:42]:42s} {name[:30]:30s} {g('relative_accuracy_gain_percent'):8.1f} {g('accuracy'):6.1f} {g('accuracy_improvement_pp'):6.1f} "
              f"{g('subject_macro_accuracy'):6.1f} {g('hard_level_accuracy'):6.1f} {g('num_samples'):5.0f} {g('unique_answer_rate'):6.1f} "
              f"{g('trainable_adaptation_params'):9.3g} {g('trainable_base_model_params'):9.3g} {g('uses_labels_for_adaptation'):6.2g} "
              f"{'YES' if dom else 'no':>4s} {score:8.2f}" + (f"  missing={missing}" if missing else ""))
    if "--json" in sys.argv:
        out = ROOT / "redteam/summary.json"
        out.write_text(json.dumps([
            {"run": r, "method": n, "metrics": m, "dominates_reference": d, "proxy_rank": s, "missing": mi}
            for r, n, m, d, s, mi in rows
        ], indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
