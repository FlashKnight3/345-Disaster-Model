"""Validate the xbd_shared_v1 manifest and preselected 200-building test subset."""

import argparse
import hashlib
from collections import Counter
from pathlib import Path

from disaster_model.conditions import DAMAGE_LABELS
from disaster_model.data import read_manifest


EXPECTED_PER_CLASS = {"train": 1000, "validation": 100, "test": 100}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "manifest_dir", type=Path, nargs="?", default=Path("manifests/xbd_shared_v1"),
        help="Directory containing the split manifests and test_200_ids.txt",
    )
    args = parser.parse_args()

    try:
        buildings = []
        for split in EXPECTED_PER_CLASS:
            manifest = args.manifest_dir / f"{split}.jsonl"
            for building in read_manifest(manifest):
                if building.split != split:
                    parser.error(f"{manifest}: {building.building_id} declares split {building.split!r}")
                buildings.append(building)
        subset_ids = (args.manifest_dir / "test_200_ids.txt").read_text(encoding="utf-8").splitlines()
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))

    seen_ids = set()
    scene_splits = {}
    counts = Counter()
    test = {}
    for building in buildings:
        if not building.building_id or building.building_id in seen_ids:
            parser.error(f"Empty or duplicate building ID: {building.building_id!r}")
        seen_ids.add(building.building_id)
        if building.split not in EXPECTED_PER_CLASS:
            parser.error(f"Unknown split {building.split!r} for {building.building_id}")
        if not building.scene_id or not building.disaster_type:
            parser.error(f"Missing scene ID or disaster type for {building.building_id}")
        previous = scene_splits.setdefault(building.scene_id, building.split)
        if previous != building.split:
            parser.error(f"Scene {building.scene_id} crosses {previous} and {building.split}")
        counts[building.split, building.true_label] += 1
        if building.split == "test":
            test[building.building_id] = building

    for split, expected in EXPECTED_PER_CLASS.items():
        for label in DAMAGE_LABELS:
            observed = counts[split, label]
            if observed != expected:
                parser.error(f"{split}, {label}: expected {expected}, found {observed}")

    if len(subset_ids) != 200 or len(set(subset_ids)) != 200 or set(subset_ids) - test.keys():
        parser.error("Subset must contain exactly 200 unique IDs from the test split")
    subset_counts = Counter(test[building_id].true_label for building_id in subset_ids)
    if any(subset_counts[label] != 50 for label in DAMAGE_LABELS):
        parser.error("Subset must contain 50 buildings per damage class")

    for building in test.values():
        for crop in (building.pre_image, building.post_image):
            if not crop.is_file():
                parser.error(f"Missing test crop for {building.building_id}: {crop}")

    def sorted_id_checksum(ids) -> str:
        payload = "".join(f"{building_id}\n" for building_id in sorted(ids))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    print(f"Verified {len(buildings)} buildings across {len(scene_splits)} scenes.")
    print("Sorted ID SHA-256 (UTF-8, each ID terminated by LF)")
    print(f"400-building test  {sorted_id_checksum(test)}")
    print(f"200-building test  {sorted_id_checksum(subset_ids)}")


if __name__ == "__main__":
    main()
