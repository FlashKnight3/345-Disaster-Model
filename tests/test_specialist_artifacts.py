"""Recompute saved test scores from per-building predictions without a model."""

import csv
import hashlib
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "manifests" / "specialist_v1" / "test.jsonl"
ARTIFACTS = ROOT / "artifacts" / "specialist_v1"
LABELS = ("no damage", "minor damage", "major damage", "destroyed")
PROBABILITY_COLUMNS = ("p_no_damage", "p_minor_damage", "p_major_damage", "p_destroyed")


class SpecialistArtifactTest(unittest.TestCase):
    def test_400_building_predictions_match_saved_metrics(self):
        manifest = {row["building_id"]: row for row in (
            json.loads(line) for line in MANIFEST.read_text().splitlines()
        )}
        comparison = json.loads((ARTIFACTS / "comparison.json").read_text())
        self.assertEqual(comparison["test_manifest_sha256"], hashlib.sha256(MANIFEST.read_bytes()).hexdigest())
        self.assertEqual(len(manifest), 400)
        for stage in ("head", "fine_tune"):
            with (ARTIFACTS / f"{stage}_predictions.csv").open(newline="") as file:
                rows = list(csv.DictReader(file))
            metrics = json.loads((ARTIFACTS / f"{stage}_metrics.json").read_text())
            self.assertEqual({row["building_id"] for row in rows}, set(manifest))
            self.assertEqual(len(rows), 400)
            matrix = [[0] * 4 for _ in range(4)]
            for row in rows:
                source = manifest[row["building_id"]]
                self.assertEqual(row["scene_id"], source["scene_id"])
                self.assertEqual(row["true_label"], source["true_label"])
                probs = [float(row[key]) for key in PROBABILITY_COLUMNS]
                self.assertAlmostEqual(sum(probs), 1.0, places=5)
                self.assertEqual(row["predicted_label"], LABELS[max(range(4), key=probs.__getitem__)])
                matrix[LABELS.index(row["true_label"])][LABELS.index(row["predicted_label"])] += 1
            self.assertEqual(matrix, metrics["confusion_matrix"])
            accuracy = sum(matrix[i][i] for i in range(4)) / 400
            self.assertAlmostEqual(accuracy, metrics["accuracy"])
            f1_values = []
            for i in range(4):
                tp = matrix[i][i]
                fp = sum(matrix[r][i] for r in range(4)) - tp
                fn = sum(matrix[i]) - tp
                f1_values.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)
            self.assertAlmostEqual(sum(f1_values) / 4, metrics["macro_f1"])
            self.assertAlmostEqual(metrics["macro_f1"], comparison["models"][stage]["macro_f1"])


if __name__ == "__main__":
    unittest.main()
