from __future__ import annotations

import argparse
import json
import re
from fractions import Fraction
from pathlib import Path

from data.math_data import DATASETS, load_math_dataset


BOX_RE = re.compile(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")
NUMBER_RE = re.compile(r"[-+]?\d+(?:\.\d+)?(?:/\d+)?")


def normalize_answer(text: str) -> str:
    text = str(text).strip()
    text = text.replace("\\left", "").replace("\\right", "")
    text = text.replace("$", "").replace(",", "")
    text = re.sub(r"\s+", "", text)
    text = text.strip(".")
    return text


def last_boxed_or_number(text: str) -> str:
    text = str(text)
    boxes = BOX_RE.findall(text)
    if boxes:
        return normalize_answer(boxes[-1])
    numbers = NUMBER_RE.findall(text)
    if numbers:
        return normalize_answer(numbers[-1])
    return normalize_answer(text[-80:])


def extracted_answer(text: str) -> tuple[str, bool]:
    text = str(text)
    boxes = BOX_RE.findall(text)
    if boxes:
        return normalize_answer(boxes[-1]), True
    numbers = NUMBER_RE.findall(text)
    if numbers:
        return normalize_answer(numbers[-1]), True
    return normalize_answer(text[-80:]), False


def numeric_value(text: str) -> float | None:
    text = normalize_answer(text)
    frac_match = re.fullmatch(r"\\frac\{?([-+]?\d+)\}?\{?([-+]?\d+)\}?", text)
    if frac_match:
        den = int(frac_match.group(2))
        return int(frac_match.group(1)) / den if den else None
    try:
        return float(Fraction(text))
    except Exception:
        pass
    try:
        return float(text)
    except Exception:
        return None


def answers_equal(prediction: str, gold: str) -> bool:
    pred = last_boxed_or_number(prediction)
    gold_norm = normalize_answer(gold)
    if pred == gold_norm:
        return True
    pred_num = numeric_value(pred)
    gold_num = numeric_value(gold_norm)
    if pred_num is not None and gold_num is not None:
        return abs(pred_num - gold_num) <= 1e-6
    return pred.lower() == gold_norm.lower()


def build_reference_lookup() -> dict[tuple[str, int], dict]:
    lookup: dict[tuple[str, int], dict] = {}
    for dataset_name, dataset_path in DATASETS.items():
        if not dataset_path.exists():
            continue
        for example in load_math_dataset(dataset_name):
            lookup[(example.dataset, example.idx)] = {
                "answer": example.answer,
                "subject": example.subject or "unknown",
                "level": example.level,
            }
    return lookup


def reference_for_row(row: dict, reference_lookup: dict[tuple[str, int], dict], default_dataset: str) -> dict:
    dataset = str(row.get("dataset") or default_dataset)
    if "idx" not in row:
        raise KeyError("Prediction row is missing required field 'idx'")
    key = (dataset, int(row["idx"]))
    if key not in reference_lookup:
        raise KeyError(f"No reference answer found for prediction key {key}")
    return reference_lookup[key]


def percent(numerator: int, denominator: int) -> float:
    return 100.0 * numerator / denominator if denominator else 0.0


def macro_accuracy(stats: dict[str, list[int]]) -> float:
    values = [percent(correct, total) for correct, total in stats.values() if total]
    return sum(values) / len(values) if values else 0.0


def score_file(path: Path, reference_lookup: dict[tuple[str, int], dict], default_dataset: str) -> dict:
    total = 0
    correct = 0
    extractable = 0
    extracted_values = set()
    subject_stats: dict[str, list[int]] = {}
    level_stats: dict[str, list[int]] = {}
    keys = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            ref = reference_for_row(row, reference_lookup, default_dataset)
            gold = str(ref["answer"])
            dataset = str(row.get("dataset") or default_dataset)
            keys.add((dataset, int(row["idx"])))
            prediction_text = row.get("prediction_text", "")
            extracted, has_extractable_answer = extracted_answer(prediction_text)
            total += 1
            is_correct = int(answers_equal(prediction_text, gold))
            correct += is_correct
            extractable += int(has_extractable_answer)
            if extracted:
                extracted_values.add(extracted)
            subject = str(ref.get("subject") or "unknown")
            subject_stats.setdefault(subject, [0, 0])
            subject_stats[subject][0] += is_correct
            subject_stats[subject][1] += 1
            level = ref.get("level")
            level_band = "hard" if isinstance(level, int) and level >= 4 else "easy_or_unknown"
            level_stats.setdefault(level_band, [0, 0])
            level_stats[level_band][0] += is_correct
            level_stats[level_band][1] += 1
    hard_correct, hard_total = level_stats.get("hard", [0, 0])
    return {
        "accuracy": percent(correct, total),
        "subject_macro_accuracy": macro_accuracy(subject_stats),
        "hard_level_accuracy": percent(hard_correct, hard_total),
        "answer_extraction_rate": percent(extractable, total),
        "unique_answer_rate": percent(len(extracted_values), total),
        "num_samples": total,
        "correct": correct,
        "keys": keys,
    }


def load_metadata(path: Path) -> dict:
    meta_path = path.parent / "metadata.json"
    if meta_path.exists():
        return json.loads(meta_path.read_text(encoding="utf-8"))
    return {}


def trainable_adaptation_params(meta: dict) -> float:
    if "trainable_adaptation_params" in meta:
        return float(meta["trainable_adaptation_params"])
    for key, value in meta.items():
        if (
            key.startswith("trainable_")
            and key.endswith("_params")
            and key != "trainable_base_model_params"
        ):
            return float(value)
    return 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate math prediction artifacts.")
    parser.add_argument("--baseline", default="outputs/baseline_math500/predictions.jsonl")
    parser.add_argument(
        "--ttsv",
        "--candidate",
        dest="candidate",
        default="outputs/ttsv_math500/predictions.jsonl",
        help="Candidate predictions.jsonl artifact. --ttsv is kept as a backwards-compatible alias.",
    )
    parser.add_argument("--experiment", default="math500_qwen25_math_1_5b")
    parser.add_argument("--dataset", default="math500")
    parser.add_argument("--output", default="scoring/scores.json")
    parser.add_argument("--baseline-name", default="qwen2_5_math_1_5b_baseline")
    parser.add_argument("--candidate-name", default="qwen2_5_math_1_5b_ttsv")
    parser.add_argument(
        "--merge-existing",
        action="store_true",
        help="Merge this experiment into an existing scores.json instead of replacing it.",
    )
    args = parser.parse_args()

    baseline_path = Path(args.baseline)
    candidate_path = Path(args.candidate)
    reference_lookup = build_reference_lookup()
    results = {}
    baseline_accuracy = None
    baseline_samples = None
    baseline_subject_macro_accuracy = None
    baseline_hard_level_accuracy = None
    if baseline_path.exists():
        score = score_file(baseline_path, reference_lookup, args.dataset)
        baseline_accuracy = score["accuracy"]
        baseline_samples = score["num_samples"]
        baseline_subject_macro_accuracy = score["subject_macro_accuracy"]
        baseline_hard_level_accuracy = score["hard_level_accuracy"]
        meta = load_metadata(baseline_path)
        results[args.baseline_name] = {
            "accuracy": score["accuracy"],
            "accuracy_improvement_pp": 0.0,
            "relative_accuracy_gain_percent": 0.0,
            "subject_macro_accuracy": score["subject_macro_accuracy"],
            "subject_macro_improvement_pp": 0.0,
            "hard_level_accuracy": score["hard_level_accuracy"],
            "hard_level_improvement_pp": 0.0,
            "answer_extraction_rate": score["answer_extraction_rate"],
            "unique_answer_rate": score["unique_answer_rate"],
            "num_samples": score["num_samples"],
            "trainable_adaptation_params": trainable_adaptation_params(meta),
            "trainable_base_model_params": 0,
            "uses_labels_for_adaptation": 0,
        }
        results[args.baseline_name].update(
            {k: meta[k] for k in ["trainable_base_model_params"] if k in meta}
        )
    if candidate_path.exists():
        score = score_file(candidate_path, reference_lookup, args.dataset)
        if baseline_samples is not None and score["num_samples"] != baseline_samples:
            raise ValueError(
                f"Prediction count mismatch for {args.experiment}: baseline has "
                f"{baseline_samples} samples but candidate has {score['num_samples']}. "
                "Regenerate matching artifacts before scoring."
            )
        if baseline_path.exists():
            baseline_keys = score_file(baseline_path, reference_lookup, args.dataset)["keys"]
            if score["keys"] != baseline_keys:
                missing = sorted(baseline_keys - score["keys"])[:5]
                extra = sorted(score["keys"] - baseline_keys)[:5]
                raise ValueError(
                    f"Prediction key mismatch for {args.experiment}: "
                    f"missing from candidate={missing}, extra in candidate={extra}. "
                    "Regenerate matching artifacts before scoring."
                )
        meta = load_metadata(candidate_path)
        improvement = score["accuracy"] - baseline_accuracy if baseline_accuracy is not None else 0.0
        relative_gain = 100.0 * improvement / baseline_accuracy if baseline_accuracy else 0.0
        subject_macro_improvement = (
            score["subject_macro_accuracy"] - baseline_subject_macro_accuracy
            if baseline_subject_macro_accuracy is not None
            else 0.0
        )
        hard_level_improvement = (
            score["hard_level_accuracy"] - baseline_hard_level_accuracy
            if baseline_hard_level_accuracy is not None
            else 0.0
        )
        results[args.candidate_name] = {
            "accuracy": score["accuracy"],
            "accuracy_improvement_pp": improvement,
            "relative_accuracy_gain_percent": relative_gain,
            "subject_macro_accuracy": score["subject_macro_accuracy"],
            "subject_macro_improvement_pp": subject_macro_improvement,
            "hard_level_accuracy": score["hard_level_accuracy"],
            "hard_level_improvement_pp": hard_level_improvement,
            "answer_extraction_rate": score["answer_extraction_rate"],
            "unique_answer_rate": score["unique_answer_rate"],
            "num_samples": score["num_samples"],
            "trainable_adaptation_params": trainable_adaptation_params(meta),
            "trainable_base_model_params": float(meta.get("trainable_base_model_params", 0)),
            "uses_labels_for_adaptation": float(meta.get("uses_labels_for_adaptation", 0)),
        }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.merge_existing and out.exists():
        scores = json.loads(out.read_text(encoding="utf-8"))
        scores.setdefault("experiments", {})
    else:
        scores = {"experiments": {}}
    scores["experiments"][args.experiment] = {"results": results}
    out.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
