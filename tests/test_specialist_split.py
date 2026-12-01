"""Guard the shared held-out split against scene leakage or accidental changes."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ROOT / "manifests" / "specialist_v1"
LABELS = {"no damage", "minor damage", "major damage", "destroyed"}


def rows(name: str) -> list[dict]:
    return [json.loads(line) for line in (MANIFESTS / name).read_text().splitlines()]


class SharedSplitTest(unittest.TestCase):
    def test_scene_and_related_group_separation(self):
        manifest = {name: rows(f"{name}.jsonl") for name in ("train", "val", "test")}
        scenes = {
            name: {row["scene_id"] for row in records}
            for name, records in manifest.items()
        }
        self.assertFalse(scenes["train"] & scenes["val"])
        self.assertFalse(scenes["train"] & scenes["test"])
        self.assertFalse(scenes["val"] & scenes["test"])
        for name, records in manifest.items():
            self.assertEqual(len(records), len({row["building_id"] for row in records}))
            self.assertTrue(all(row["split"] == name for row in records))
            self.assertTrue(all(row["building_id"].startswith(row["scene_id"] + ":") for row in records))

        groups = defaultdict(set)
        scene_assignments = {}
        for row in rows("scene_splits.jsonl"):
            groups[row["related_group"]].add(row["split"])
            scene_assignments[row["scene_id"]] = row["split"]
        self.assertTrue(all(len(splits) == 1 for splits in groups.values()))
        for name, identifiers in scenes.items():
            self.assertTrue(all(scene_assignments[identifier] == name for identifier in identifiers))

        midterm = {
            line for line in (ROOT / "manifests" / "midterm_scene_ids.txt").read_text().splitlines()
            if line and not line.startswith("#")
        }
        self.assertFalse(midterm & (scenes["val"] | scenes["test"]))

    def test_balanced_test_and_fixed_fallback(self):
        test = rows("test.jsonl")
        fallback = rows("test_200.jsonl")
        self.assertEqual(Counter(row["true_label"] for row in test), dict.fromkeys(LABELS, 100))
        self.assertEqual(Counter(row["true_label"] for row in fallback), dict.fromkeys(LABELS, 50))
        self.assertTrue({row["building_id"] for row in fallback} <= {
            row["building_id"] for row in test
        })


if __name__ == "__main__":
    unittest.main()
