"""Derive exact shared 200-building fallback metrics from the 400-building run."""

import argparse
import csv
import json
from pathlib import Path

from disaster_model.conditions import DAMAGE_LABELS
from disaster_model.specialist_metrics import classification_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("manifests/specialist_v1/test_200.jsonl"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/specialist_v1"))
    args = parser.parse_args()
    fallback = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines()]
    wanted = {row["building_id"] for row in fallback}
    if len(wanted) != len(fallback):
        raise ValueError("Fallback manifest has duplicate building IDs")
    comparison = {"n": len(wanted), "manifest": str(args.manifest), "models": {}}
    for stage in ("head", "fine_tune"):
        source = args.artifacts / f"{stage}_predictions.csv"
        with source.open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            fieldnames = reader.fieldnames
            rows = [row for row in reader if row["building_id"] in wanted]
        if len(rows) != len(wanted) or {row["building_id"] for row in rows} != wanted:
            raise ValueError(f"{source} does not cover every fallback building")
        true_indices = [DAMAGE_LABELS.index(row["true_label"]) for row in rows]
        predicted_indices = [DAMAGE_LABELS.index(row["predicted_label"]) for row in rows]
        metrics = classification_metrics(true_indices, predicted_indices)
        comparison["models"][stage] = {
            "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"],
        }
        with (args.artifacts / f"{stage}_predictions_200.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        (args.artifacts / f"{stage}_metrics_200.json").write_text(
            json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
        )
        print(f"{stage} fallback: n={metrics['n']} accuracy={metrics['accuracy']:.3f} "
              f"macro-F1={metrics['macro_f1']:.3f}")
    (args.artifacts / "comparison_200.json").write_text(
        json.dumps(comparison, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
