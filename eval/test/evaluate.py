from __future__ import annotations

import argparse
import hashlib
import json
import re
from fractions import Fraction
from pathlib import Path

from data.math_data import DATASETS, load_math_dataset


BOX_RE = re.compile(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")
NUMBER_RE = re.compile(r"[-+]?\d+(?:\.\d+)?(?:/\d+)?")
EXPERIMENT = "math500_qwen25_math_1_5b"
DATASET = "math500"
SPLIT_SEED = "ttsv-math500-gym-v105"
SLICE = "test"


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


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_metadata(prediction_path: Path) -> dict:
    meta_path = prediction_path.parent / "metadata.json"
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


def stable_split_key(row: dict, default_dataset: str) -> str:
    dataset = str(row.get("dataset") or default_dataset)
    return f"{dataset}:{int(row['idx'])}"


def reference_for_row(row: dict, reference_lookup: dict[tuple[str, int], dict], default_dataset: str) -> dict:
    dataset = str(row.get("dataset") or default_dataset)
    key = (dataset, int(row["idx"]))
    if key in reference_lookup:
        return reference_lookup[key]
    raise KeyError(f"No reference answer found for prediction key {key}")


def split_bucket_for_key(key: str, reference_lookup: dict[tuple[str, int], dict]) -> str:
    dataset, idx_text = key.rsplit(":", 1)
    ref = reference_lookup.get((dataset, int(idx_text)), {})
    subject = str(ref.get("subject") or "unknown")
    level = ref.get("level")
    level_band = "hard" if isinstance(level, int) and level >= 4 else "easy_or_unknown"
    return f"{subject}:{level_band}"


def selected_keys_for_slice(
    rows: list[dict],
    reference_lookup: dict[tuple[str, int], dict],
    default_dataset: str,
) -> set[str]:
    buckets: dict[str, list[str]] = {}
    for row in rows:
        key = stable_split_key(row, default_dataset)
        bucket = split_bucket_for_key(key, reference_lookup)
        buckets.setdefault(bucket, []).append(key)

    selected: set[str] = set()
    for bucket_keys in buckets.values():
        ordered = sorted(
            set(bucket_keys),
            key=lambda key: hashlib.blake2b(
                f"{SPLIT_SEED}:{key}".encode("utf-8"),
                digest_size=8,
            ).hexdigest(),
        )
        selected.update(ordered[len(ordered) // 2 :])
    return selected


def extracted_answer(text: str) -> tuple[str, bool]:
    text = str(text)
    boxes = BOX_RE.findall(text)
    if boxes:
        return normalize_answer(boxes[-1]), True
    numbers = NUMBER_RE.findall(text)
    if numbers:
        return normalize_answer(numbers[-1]), True
    return normalize_answer(text[-80:]), False


def percent(numerator: int, denominator: int) -> float:
    return 100.0 * numerator / denominator if denominator else 0.0


def macro_accuracy(stats: dict[str, list[int]]) -> float:
    values = [percent(correct, total) for correct, total in stats.values() if total]
    return sum(values) / len(values) if values else 0.0


def score_rows(
    rows: list[dict],
    selected_keys: set[str],
    reference_lookup: dict[tuple[str, int], dict],
    default_dataset: str,
) -> dict:
    total = 0
    correct = 0
    extractable = 0
    extracted_values = set()
    subject_stats: dict[str, list[int]] = {}
    level_stats: dict[str, list[int]] = {}
    seen_keys = set()
    for row in rows:
        if str(row.get("dataset") or default_dataset) != default_dataset:
            continue
        key = stable_split_key(row, default_dataset)
        if key not in selected_keys:
            continue
        ref = reference_for_row(row, reference_lookup, default_dataset)
        gold = str(ref["answer"])
        prediction_text = row.get("prediction_text", "")
        extracted, has_extractable_answer = extracted_answer(prediction_text)
        total += 1
        seen_keys.add(key)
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
        "keys": seen_keys,
    }


def score_name(path: Path, meta: dict) -> str:
    explicit = meta.get("score_name") or meta.get("method_name")
    if explicit:
        return sanitize_method_name(str(explicit))
    mode = str(meta.get("mode") or "").lower()
    dataset = str(meta.get("dataset") or "").lower()
    if mode == "baseline" and dataset == DATASET:
        return "qwen2_5_math_1_5b_baseline"
    if mode == "ttsv" and dataset == DATASET and path.parent.name == "ttsv_math500":
        return "qwen2_5_math_1_5b_ttsv"
    return sanitize_method_name(path.parent.name)


def sanitize_method_name(name: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_]+", "_", name.strip())
    clean = re.sub(r"_+", "_", clean).strip("_")
    if not clean:
        raise ValueError("Cannot derive a non-empty method name")
    return clean


def discover_prediction_files(output_root: Path, dataset: str) -> list[Path]:
    candidates = []
    for path in sorted(output_root.glob("*/predictions.jsonl")):
        meta = load_metadata(path)
        if meta.get("dataset") == dataset:
            candidates.append(path)
            continue
        rows = load_jsonl(path)
        if any(str(row.get("dataset") or dataset) == dataset for row in rows[:5]):
            candidates.append(path)
    return candidates


def choose_baseline(paths: list[Path], requested: Path | None, dataset: str) -> Path:
    if requested is not None:
        if not requested.exists():
            raise FileNotFoundError(f"Baseline predictions not found: {requested}")
        return requested
    preferred = Path("outputs/baseline_math500/predictions.jsonl")
    if preferred.exists():
        return preferred
    for path in paths:
        meta = load_metadata(path)
        if str(meta.get("mode") or "").lower() == "baseline" and meta.get("dataset") == dataset:
            return path
    raise FileNotFoundError("No baseline prediction artifact found for MATH500")


def add_prediction_files(paths: list[Path], extra_paths: list[str]) -> list[Path]:
    merged = list(paths)
    seen = {path.resolve() for path in merged if path.exists()}
    for raw in extra_paths:
        path = Path(raw)
        if not path.exists():
            raise FileNotFoundError(f"Prediction artifact not found: {path}")
        resolved = path.resolve()
        if resolved not in seen:
            merged.append(path)
            seen.add(resolved)
    return merged


def result_metrics(score: dict, meta: dict, baseline_score: dict | None) -> dict:
    baseline_accuracy = baseline_score["accuracy"] if baseline_score is not None else None
    improvement = score["accuracy"] - baseline_accuracy if baseline_accuracy is not None else 0.0
    relative_gain = 100.0 * improvement / baseline_accuracy if baseline_accuracy else 0.0
    subject_macro_improvement = (
        score["subject_macro_accuracy"] - baseline_score["subject_macro_accuracy"]
        if baseline_score is not None
        else 0.0
    )
    hard_level_improvement = (
        score["hard_level_accuracy"] - baseline_score["hard_level_accuracy"]
        if baseline_score is not None
        else 0.0
    )
    return {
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


def train_method_keys(train_scores_path: Path, experiment: str) -> set[str] | None:
    if not train_scores_path.exists():
        return None
    train_scores = json.loads(train_scores_path.read_text(encoding="utf-8"))
    exp = train_scores.get("experiments", {}).get(experiment, {})
    results = exp.get("results", {})
    return {name for name in results if not name.startswith("_")}


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the held-out test slice of MATH500 artifacts.")
    parser.add_argument("--output-root", default="outputs")
    parser.add_argument("--baseline", default=None)
    parser.add_argument("--experiment", default=EXPERIMENT)
    parser.add_argument("--dataset", default=DATASET)
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    parser.add_argument("--output", default="scoring/scores_test.json")
    parser.add_argument(
        "--prediction-file",
        action="append",
        default=[],
        help="Additional predictions.jsonl artifact to score in addition to output-root enumeration.",
    )
    args = parser.parse_args()

    output_root = Path(args.output_root)
    paths = add_prediction_files(discover_prediction_files(output_root, args.dataset), args.prediction_file)
    baseline_path = choose_baseline(paths, Path(args.baseline) if args.baseline else None, args.dataset)
    if baseline_path not in paths:
        paths.insert(0, baseline_path)
    paths = [baseline_path] + [path for path in paths if path != baseline_path]

    allowed_methods = train_method_keys(Path(args.train_scores), args.experiment)
    path_by_method = {score_name(path, load_metadata(path)): path for path in paths}
    if allowed_methods is not None:
        missing = sorted(allowed_methods - set(path_by_method))
        if missing:
            raise FileNotFoundError(
                "Train scored methods without matching test artifacts: "
                + ", ".join(missing)
            )
        baseline_name = score_name(baseline_path, load_metadata(baseline_path))
        ordered_names = [baseline_name] + [
            name for name in sorted(allowed_methods) if name != baseline_name
        ]
        paths = [path_by_method[name] for name in ordered_names]

    reference_lookup = build_reference_lookup()
    baseline_rows = [
        row for row in load_jsonl(baseline_path)
        if str(row.get("dataset") or args.dataset) == args.dataset
    ]
    selected_keys = selected_keys_for_slice(baseline_rows, reference_lookup, args.dataset)

    results = {}
    baseline_score = None
    baseline_keyset = None
    for path in paths:
        meta = load_metadata(path)
        name = score_name(path, meta)
        rows = load_jsonl(path)
        score = score_rows(rows, selected_keys, reference_lookup, args.dataset)
        if score["num_samples"] == 0:
            continue
        if path == baseline_path:
            baseline_score = score
            baseline_keyset = score["keys"]
        elif baseline_keyset is not None and score["keys"] != baseline_keyset:
            raise ValueError(
                f"{name} scored a different test-slice key set than the baseline. "
                "Regenerate matching prediction artifacts before scoring."
            )
        results[name] = result_metrics(score, meta, baseline_score)

    if baseline_score is None:
        raise RuntimeError("Baseline artifact did not produce any test-slice scores")
    if allowed_methods is not None and set(results) != allowed_methods:
        raise RuntimeError(
            "Test result methods do not match train result methods: "
            f"train={sorted(allowed_methods)} test={sorted(results)}"
        )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    scores = {
        "_slice": SLICE,
        "experiments": {
            args.experiment: {
                "_slice": SLICE,
                "results": results,
            }
        },
    }
    out.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
