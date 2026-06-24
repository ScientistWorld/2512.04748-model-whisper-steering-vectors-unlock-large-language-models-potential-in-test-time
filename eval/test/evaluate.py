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
SPLIT_SEED = "ttsv-math500-gym-v1"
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


def build_gold_lookup() -> dict[tuple[str, int], str]:
    lookup: dict[tuple[str, int], str] = {}
    for dataset_name, dataset_path in DATASETS.items():
        if not dataset_path.exists():
            continue
        for example in load_math_dataset(dataset_name):
            lookup[(example.dataset, example.idx)] = example.answer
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


def stable_split_key(row: dict, default_dataset: str) -> str:
    dataset = str(row.get("dataset") or default_dataset)
    return f"{dataset}:{int(row['idx'])}"


def test_keys(rows: list[dict], default_dataset: str) -> set[str]:
    keys = sorted(
        {stable_split_key(row, default_dataset) for row in rows},
        key=lambda key: hashlib.blake2b(
            f"{SPLIT_SEED}:{key}".encode("utf-8"),
            digest_size=8,
        ).hexdigest(),
    )
    midpoint = len(keys) // 2
    return set(keys[midpoint:])


def gold_for_row(row: dict, gold_lookup: dict[tuple[str, int], str], default_dataset: str) -> str:
    dataset = str(row.get("dataset") or default_dataset)
    key = (dataset, int(row["idx"]))
    if key in gold_lookup:
        return gold_lookup[key]
    if "gold" in row:
        return str(row["gold"])
    raise KeyError(f"No reference answer found for prediction key {key}")


def score_rows(
    rows: list[dict],
    selected_keys: set[str],
    gold_lookup: dict[tuple[str, int], str],
    default_dataset: str,
) -> dict:
    total = 0
    correct = 0
    entropies = []
    seen_keys = set()
    for row in rows:
        if str(row.get("dataset") or default_dataset) != default_dataset:
            continue
        key = stable_split_key(row, default_dataset)
        if key not in selected_keys:
            continue
        gold = gold_for_row(row, gold_lookup, default_dataset)
        total += 1
        seen_keys.add(key)
        correct += int(answers_equal(row.get("prediction_text", ""), gold))
        if "response_entropy_mean" in row:
            entropies.append(float(row["response_entropy_mean"]))
    return {
        "accuracy": 100.0 * correct / total if total else 0.0,
        "num_samples": total,
        "correct": correct,
        "mean_response_entropy": sum(entropies) / len(entropies) if entropies else 0.0,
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


def result_metrics(score: dict, meta: dict, baseline_accuracy: float | None) -> dict:
    improvement = score["accuracy"] - baseline_accuracy if baseline_accuracy is not None else 0.0
    relative_gain = 100.0 * improvement / baseline_accuracy if baseline_accuracy else 0.0
    return {
        "accuracy": score["accuracy"],
        "accuracy_improvement_pp": improvement,
        "relative_accuracy_gain_percent": relative_gain,
        "num_samples": score["num_samples"],
        "trainable_ttsv_params": float(meta.get("trainable_ttsv_params", 0)),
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

    gold_lookup = build_gold_lookup()
    baseline_rows = [
        row for row in load_jsonl(baseline_path)
        if str(row.get("dataset") or args.dataset) == args.dataset
    ]
    selected_keys = test_keys(baseline_rows, args.dataset)

    results = {}
    baseline_accuracy = None
    baseline_keyset = None
    for path in paths:
        meta = load_metadata(path)
        name = score_name(path, meta)
        rows = load_jsonl(path)
        score = score_rows(rows, selected_keys, gold_lookup, args.dataset)
        if score["num_samples"] == 0:
            continue
        if path == baseline_path:
            baseline_accuracy = score["accuracy"]
            baseline_keyset = score["keys"]
        elif baseline_keyset is not None and score["keys"] != baseline_keyset:
            raise ValueError(
                f"{name} scored a different test-slice key set than the baseline. "
                "Regenerate matching prediction artifacts before scoring."
            )
        results[name] = result_metrics(score, meta, baseline_accuracy)

    if baseline_accuracy is None:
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
