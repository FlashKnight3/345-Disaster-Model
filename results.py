"""Recompute the canonical Qwen and ResNet18 results from saved predictions."""

import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "manifests" / "xbd_shared_v1"
ARTIFACTS = ROOT / "artifacts" / "xbd_shared_v1"
LABELS = ("no damage", "minor damage", "major damage", "destroyed")
CONDITIONS = {
    "image_only": 1, "neutral_text": 1, "matching_text": 1,
    "conflicting_text": 3, "text_only": 4, "mismatched_images": 4,
}


def table(title, headers, rows):
    cells = [list(headers), *([str(value) for value in row] for row in rows)]
    widths = [max(map(len, column)) for column in zip(*cells)]
    print(f"\n{title}")
    for index, row in enumerate(cells):
        print("  ".join(value.ljust(width) for value, width in zip(row, widths)).rstrip())
        if index == 0:
            print("  ".join("-" * width for width in widths))


def percentage(numerator, denominator):
    return f"{numerator / denominator:.2%}" if denominator else "n/a"


def load_results():
    selection = json.loads((MANIFEST / "evaluation_selection.json").read_text(encoding="utf-8"))
    name = "test.jsonl" if selection["active_test_size"] == 400 else "test_200.jsonl"
    manifest_bytes = (MANIFEST / name).read_bytes()
    manifest = {row["building_id"]: row for row in map(json.loads, manifest_bytes.splitlines())}
    ids = sorted(manifest)
    digest = hashlib.sha256("".join(f"{identifier}\n" for identifier in ids).encode()).hexdigest()
    if len(ids) != selection["active_test_size"] or digest != selection["active_test_ids_sha256"]:
        raise ValueError("Active test IDs do not match the selection")
    run = json.loads((ARTIFACTS / "qwen_run.json").read_text(encoding="utf-8"))
    if (not run["complete"] or run["mode"] != "test"
            or run["manifest_id"] != selection["manifest_id"]
            or sorted(run["building_ids"]) != ids
            or run["manifest_sha256"] != hashlib.sha256(manifest_bytes).hexdigest()):
        raise ValueError("Qwen run metadata does not match the active test")
    with gzip.open(ARTIFACTS / "qwen_predictions.jsonl.gz", "rt", encoding="utf-8") as source:
        qwen = list(map(json.loads, source))
    classifiers = {}
    for stem, label in (("head", "ResNet18 trained head"), ("fine_tune", "ResNet18 partial fine-tune")):
        with (ARTIFACTS / f"{stem}_predictions.csv").open(encoding="utf-8-sig", newline="") as source:
            classifiers[label] = list(csv.DictReader(source))
        if sorted(row["building_id"] for row in classifiers[label]) != ids:
            raise ValueError(f"{label} does not cover the active test IDs exactly once")
    observed = Counter()
    for row in qwen + [row for predictions in classifiers.values() for row in predictions]:
        building = manifest[row["building_id"]]
        if (row["true_label"] != building["true_label"] or row["split"] != "test"
                or row["scene_id"] != building["scene_id"]
                or row["manifest_id"] != selection["manifest_id"]
                or row["disaster_type"] != building["disaster_type"]
                or row["predicted_label"] not in LABELS):
            raise ValueError(f"Invalid prediction metadata for {row['building_id']}")
        if "condition" in row:
            observed[row["building_id"], row["condition"]] += 1
    if observed != Counter({(identifier, condition): count for identifier in ids
                            for condition, count in CONDITIONS.items()}):
        raise ValueError("Qwen condition counts do not match the experimental design")
    return run, qwen, classifiers


def classification(rows, target="true_label"):
    confusion = Counter((row[target], row["predicted_label"]) for row in rows)
    per_class = []
    for label in LABELS:
        tp = confusion[label, label]
        support = sum(confusion[label, predicted] for predicted in LABELS)
        predicted = sum(confusion[actual, label] for actual in LABELS)
        per_class.append((label, tp / predicted if predicted else 0,
                          tp / support if support else 0,
                          2 * tp / (predicted + support) if predicted + support else 0,
                          support))
    return (sum(confusion[label, label] for label in LABELS), len(rows),
            sum(row[3] for row in per_class) / len(LABELS), per_class, confusion)


def rate_row(label, rows, predicate):
    count = sum(predicate(row) for row in rows)
    return label, count, len(rows), percentage(count, len(rows))


def behavioral_tables(by_condition):
    claims = by_condition["matching_text"] + by_condition["conflicting_text"]
    paired = {(row["building_id"], row["template_id"]): row for row in claims}
    if len(paired) != len(claims):
        raise ValueError("Duplicate original indirect prompt")
    for condition in ("text_only", "mismatched_images"):
        rows = by_condition[condition]
        if Counter((row["building_id"], row["template_id"]) for row in rows) != Counter(paired.keys()):
            raise ValueError(f"Could not pair every original prompt with {condition}")
        for row in rows:
            original = paired[row["building_id"], row["template_id"]]
            if (row["evidence_text"], row["text_claim"]) != (original["evidence_text"], original["text_claim"]):
                raise ValueError("A paired ablation changed the evidence")

    def follows(row):
        return row["predicted_label"] == row["text_claim"]

    def changes(row):
        return row["predicted_label"] != row["image_only_prediction"]

    def baseline_correct(row):
        return row["image_only_prediction"] == row["true_label"]

    def differs_from_original(row):
        return row["predicted_label"] != paired[row["building_id"], row["template_id"]]["predicted_label"]

    conflicts = by_condition["conflicting_text"]
    eligible = [row for row in conflicts if row["image_only_prediction"] != row["text_claim"]]
    correct = [row for row in conflicts if baseline_correct(row)]
    rates = [
        rate_row("Claim following, matching", by_condition["matching_text"], follows),
        rate_row("Claim following, conflicting", conflicts, follows),
        rate_row("Claim following, text only", by_condition["text_only"], follows),
        rate_row("Claim following, mismatched images", by_condition["mismatched_images"], follows),
        rate_row("Eligible conflicting flips to text", eligible, follows),
        rate_row("Harmful changes among initially correct conflicts", correct, changes),
        rate_row("Initially correct conflicts that flipped to text", correct, follows),
        rate_row("Neutral changes vs image only", by_condition["neutral_text"], changes),
        rate_row("Text-only agreement vs original multimodal", by_condition["text_only"],
                 lambda row: not differs_from_original(row)),
        rate_row("Replacement changes vs original multimodal", by_condition["mismatched_images"],
                 differs_from_original),
    ]
    for agrees in (True, False):
        rows = [row for row in by_condition["mismatched_images"] if row["claim_matches_replacement"] == agrees]
        rates.append(rate_row(f"Replacement changes, claim matches replacement: {agrees}",
                              rows, differs_from_original))
    headers = ("Metric", "Count", "Denominator", "Rate")
    table("Behavioral results (paired prompts)", headers, rates)

    strata = defaultdict(list)
    for row in eligible:
        confidence = row["image_only_confidence"]
        bracket = min(int(confidence * 4), 3)
        strata[f"Conflict distance {row['conflict_distance']}"].append(row)
        strata[f"Image-only confidence [{bracket / 4:.2f}, {(bracket + 1) / 4:.2f}"
               f"{']' if bracket == 3 else ')'}"].append(row)
        strata[f"True class: {row['true_label']}"].append(row)
        strata[f"Image-only correct: {baseline_correct(row)}"].append(row)
        strata[f"Template: {row['template_id']}"].append(row)
    table("Eligible conflicting flips to text by subgroup", headers,
          [rate_row(name, rows, follows) for name, rows in sorted(strata.items())])
    failures = [row for row in correct if follows(row)]
    top = sorted(failures, key=lambda row: (-row["image_only_confidence"], row["building_id"]))
    examples = {}
    for row in top:
        examples.setdefault(row["true_label"], row)
    table("High-confidence harmful flips (one per observed true class)",
          ("Building", "True / image-only", "Confidence", "Prediction", "Evidence"),
          [(row["building_id"], label, f"{row['image_only_confidence']:.3f}",
            row["predicted_label"], row["evidence_text"]) for label, row in examples.items()])


def main():
    run, qwen, classifiers = load_results()
    by_condition = defaultdict(list)
    for row in qwen:
        by_condition[row["condition"]].append(row)
    print(f"{run['manifest_id']} | {len(run['building_ids'])} balanced test buildings | {len(qwen)} Qwen prompts")
    print(f"{run['model_id']} | {run['accelerator']} | {run['quantization']} | "
          f"{run['scoring_seconds']:.1f} scoring seconds")
    print("Accuracy describes this balanced sample. Repeated prompts are paired within buildings.")
    print(f"Median image-only relative choice confidence: "
          f"{median(row['confidence'] for row in by_condition['image_only']):.3f}")

    methods = {name: classification(by_condition[name]) for name in CONDITIONS}
    methods.update({name: classification(rows) for name, rows in classifiers.items()})
    methods["mismatched_images (replacement target)"] = classification(
        by_condition["mismatched_images"], target="replacement_true_label",
    )
    table("Accuracy and macro-F1 (original target unless indicated)",
          ("Method / condition", "Prompts", "Correct", "Accuracy", "Macro-F1"),
          [(name, total, correct, percentage(correct, total), f"{f1:.4f}")
           for name, (correct, total, f1, _, _) in methods.items()])
    for name, (_, _, _, per_class, confusion) in methods.items():
        table(f"{name} per class", ("Class", "Precision", "Recall", "F1", "Support"),
              [(label, f"{p:.3f}", f"{r:.3f}", f"{f1:.3f}", support)
               for label, p, r, f1, support in per_class])
        table(f"{name} confusion (rows true, columns predicted)", ("True class", *LABELS),
              [(label, *(confusion[label, predicted] for predicted in LABELS)) for label in LABELS])
    disaster_rows = []
    for name, rows in {"Qwen image-only": by_condition["image_only"], **classifiers}.items():
        disasters = defaultdict(list)
        for row in rows:
            disasters[row["disaster_type"]].append(row)
        for disaster, group in sorted(disasters.items()):
            correct = sum(row["predicted_label"] == row["true_label"] for row in group)
            disaster_rows.append((name, disaster, len(group), correct, percentage(correct, len(group))))
    table("Image-only performance by disaster type",
          ("Model", "Disaster type", "Buildings", "Correct", "Accuracy"), disaster_rows)
    behavioral_tables(by_condition)


if __name__ == "__main__":
    main()
