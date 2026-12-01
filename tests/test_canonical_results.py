"""Check the committed shared-test outputs against the selected manifest."""

import csv
import json
from pathlib import Path
import unittest

from disaster_model.conditions import DAMAGE_LABELS
from disaster_model.shared_split import ids_sha256
from disaster_model.specialist_metrics import classification_metrics


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "manifests/xbd_shared_v1"
ARTIFACTS = ROOT / "artifacts/xbd_shared_v1"


class CanonicalResultsTest(unittest.TestCase):
    def test_both_models_match_selected_400_building_test(self):
        selection = json.loads((MANIFEST / "evaluation_selection.json").read_text())
        self.assertEqual(selection["active_test_size"], 400)
        test_rows = [json.loads(line) for line in (MANIFEST / "test.jsonl").read_text().splitlines()]
        expected = {row["building_id"]: row for row in test_rows}
        self.assertEqual(len(expected), 400)
        self.assertEqual(ids_sha256(expected), selection["active_test_ids_sha256"])

        checkpoint_hashes = set()
        for stage in ("head", "fine_tune"):
            with (ARTIFACTS / f"{stage}_predictions.csv").open(newline="") as file:
                rows = list(csv.DictReader(file))
            metrics = json.loads((ARTIFACTS / f"{stage}_metrics.json").read_text())
            by_id = {row["building_id"]: row for row in rows}
            self.assertEqual(len(rows), len(by_id))
            self.assertEqual(set(by_id), set(expected))
            self.assertEqual(metrics["manifest_id"], selection["manifest_id"])
            self.assertEqual(metrics["test_building_ids_sha256"], selection["active_test_ids_sha256"])
            self.assertEqual(metrics["n"], 400)
            self.assertEqual(metrics["stage"], stage)
            self.assertEqual({row["checkpoint_sha256"] for row in rows}, {metrics["checkpoint_sha256"]})
            checkpoint_hashes.add(metrics["checkpoint_sha256"])
            for building_id, row in by_id.items():
                self.assertEqual(row["true_label"], expected[building_id]["true_label"])
                self.assertEqual(row["scene_id"], expected[building_id]["scene_id"])
                self.assertEqual(row["manifest_id"], selection["manifest_id"])
            actual = classification_metrics(
                [DAMAGE_LABELS.index(row["true_label"]) for row in rows],
                [DAMAGE_LABELS.index(row["predicted_label"]) for row in rows],
            )
            self.assertEqual(actual["accuracy"], metrics["accuracy"])
            self.assertEqual(actual["macro_f1"], metrics["macro_f1"])
            self.assertEqual(actual["confusion_matrix"], metrics["confusion_matrix"])
        self.assertEqual(len(checkpoint_hashes), 2)


if __name__ == "__main__":
    unittest.main()
