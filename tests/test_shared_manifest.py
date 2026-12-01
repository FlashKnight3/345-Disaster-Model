"""Regression checks for canonical split reproducibility and evaluation locks."""

import json
from pathlib import Path
import tempfile
import unittest

from disaster_model.evaluation_policy import require_checkpoint_provenance, require_test_selection
from disaster_model.shared_split import build_plan, ids_sha256, read_rows, verify


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "manifests/xbd_shared_v1"


class CanonicalSplitTest(unittest.TestCase):
    def test_scene_groups_midterm_and_manifest_integrity(self):
        result = verify(MANIFEST, check_crops=False)
        self.assertEqual(result["verified_buildings"], 4800)
        self.assertEqual(result["midterm_scenes"], 12)
        self.assertGreater(result["verified_geographic_pairs"], 0)

    def test_rebuild_produces_identical_scene_assignments_and_ids(self):
        source = ROOT / "data/raw/train"
        if not source.is_dir():
            self.skipTest("Full xBD archive is local and ignored by Git")
        _, scenes, chosen, repairs = build_plan(source, ROOT / "manifests/midterm_scene_ids.txt", 345)
        self.assertEqual(scenes, read_rows(MANIFEST / "scene_groups.jsonl"))
        config = json.loads((MANIFEST / "split_config.json").read_text())
        self.assertEqual(repairs, config["capacity_repairs"])
        for split, candidates in chosen.items():
            self.assertEqual([c.building_id for c in candidates],
                             [r["building_id"] for r in read_rows(MANIFEST / f"{split}.jsonl")])

    def test_no_evaluation_before_runtime_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory)
            (destination / "split_config.json").write_bytes((MANIFEST / "split_config.json").read_bytes())
            with self.assertRaisesRegex(ValueError, "locked"):
                require_test_selection(destination, destination / "test.jsonl")

    def test_old_checkpoint_is_rejected_even_after_selection(self):
        config = json.loads((MANIFEST / "split_config.json").read_text())
        old = json.loads((ROOT / "artifacts/specialist_v1/head_history.json").read_text())["config"]
        with self.assertRaisesRegex(ValueError, "incompatible"):
            require_checkpoint_provenance(old, config)

    def test_selected_200_cannot_be_replaced_with_400(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory)
            for name in ("split_config.json", "test.jsonl", "test_200.jsonl"):
                (destination / name).write_bytes((MANIFEST / name).read_bytes())
            config = json.loads((destination / "split_config.json").read_text())
            selection = {"manifest_id": "xbd_shared_v1", "active_test_size": 200,
                         "decision_basis": "training_only_runtime", "benchmark_reference": "unit-test timing report",
                         "active_test_ids_sha256": config["test_200_building_ids_sha256"]}
            (destination / "evaluation_selection.json").write_text(json.dumps(selection))
            require_test_selection(destination, destination / "test_200.jsonl")
            with self.assertRaisesRegex(ValueError, "selected 200"):
                require_test_selection(destination, destination / "test.jsonl")
            selection["active_test_ids_sha256"] = "wrong fingerprint"
            (destination / "evaluation_selection.json").write_text(json.dumps(selection))
            with self.assertRaisesRegex(ValueError, "different candidate"):
                require_test_selection(destination, destination / "test_200.jsonl")

    def test_checksum_has_final_newline_and_sorted_order(self):
        import hashlib
        self.assertEqual(ids_sha256(["b", "a"]), hashlib.sha256(b"a\nb\n").hexdigest())

    def test_reporting_never_substitutes_old_results_for_pending_canonical(self):
        from disaster_model.specialist_reporting import specialist_table
        with tempfile.TemporaryDirectory() as directory:
            self.assertIn("pending", specialist_table(Path(directory) / "xbd_shared_v1"))
        self.assertIn("historical seed-346 exploratory", specialist_table(ROOT / "artifacts/specialist_v1"))


if __name__ == "__main__":
    unittest.main()
