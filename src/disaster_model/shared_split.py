"""Canonical, deterministic xBD shared manifests and independent safety checks."""

from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import random

from PIL import Image, __version__ as pillow_version

from .conditions import DAMAGE_LABELS
from .specialist_data import load_scenes, related_scene_groups, assign_splits, select_balanced
from .xbd import write_candidate_crops


MANIFEST_ID = "xbd_shared_v1"
SPLITS = ("train", "validation", "test")
COUNTS = {"train": 1000, "validation": 100, "test": 100}
CAPS = {"train": 20, "validation": 10, "test": 10}
MARGIN = 0.0002


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path, value):
    write_text_lf(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def write_rows(path, rows):
    write_text_lf(path, "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))


def write_text_lf(path, text):
    with Path(path).open("w", encoding="utf-8", newline="\n") as file:
        file.write(text)


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ids_sha256(ids):
    return hashlib.sha256("".join(f"{identifier}\n" for identifier in sorted(ids)).encode("utf-8")).hexdigest()


def midterm_ids(path):
    return frozenset(line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines()
                     if line.strip() and not line.lstrip().startswith("#"))


def build_plan(root, pilot_path, seed=345):
    if seed != 345:
        raise ValueError("xbd_shared_v1 requires seed 345; use a new identifier for another protocol")
    pilots = midterm_ids(pilot_path)
    scenes = load_scenes(Path(root))
    if not pilots or pilots - {scene.scene_id for scene in scenes}:
        raise ValueError("Midterm scene list is empty or contains scenes absent from the eligible archive")
    groups = related_scene_groups(scenes, MARGIN)
    assignments = assign_splits(groups, seed, pilots)
    # A seeded group draw can leave a rare class below quota. Repair only
    # using annotation counts, before selecting buildings or running models.
    def capacity(group, split):
        return Counter({label: sum(min(CAPS[split], sum(c.true_label == label for c in scene.candidates))
                                   for scene in group) for label in DAMAGE_LABELS})

    available = {split: Counter() for split in SPLITS}
    for group in groups:
        split = assignments[group[0].scene_id]
        split = "validation" if split == "val" else split
        available[split].update(capacity(group, split))
    repairs = []
    for target in SPLITS:
        for label in DAMAGE_LABELS:
            while available[target][label] < COUNTS[target]:
                eligible = []
                for group in groups:
                    source = assignments[group[0].scene_id]
                    source = "validation" if source == "val" else source
                    if source == target or any(s.scene_id in pilots for s in group):
                        continue
                    gain, loss = capacity(group, target), capacity(group, source)
                    if not gain[label] or any(available[source][c] - loss[c] < COUNTS[source] for c in DAMAGE_LABELS):
                        continue
                    key = (len(group), sum(len(s.candidates) for s in group),
                           ids_sha256([str(seed)] + [s.scene_id for s in group]))
                    eligible.append((key, group, source, gain, loss))
                if not eligible:
                    raise ValueError(f"Cannot satisfy {target} {label} quota without splitting a group or changing seed")
                _, group, source, gain, loss = min(eligible, key=lambda item: item[0])
                available[source].subtract(loss)
                available[target].update(gain)
                for scene in group:
                    assignments[scene.scene_id] = "val" if target == "validation" else target
                repairs.append({"scene_ids": sorted(s.scene_id for s in group),
                                "from_split": source, "to_split": target, "capacity_label": label})
    chosen = {}
    for offset, split in enumerate(SPLITS, 1):
        old_split = "val" if split == "validation" else split
        chosen[split] = select_balanced(scenes, assignments, old_split, COUNTS[split],
                                        CAPS[split], seed + offset,
                                        0 if split == "train" else 5)
    scene_rows = []
    for group in groups:
        identifiers = sorted(scene.scene_id for scene in group)
        group_id = ids_sha256(identifiers)[:16]
        pilot_group = bool(pilots & set(identifiers))
        for scene in group:
            before = json.loads((Path(root) / "labels" / f"{scene.scene_id}_pre_disaster.json").read_text())
            scene_rows.append({
                "scene_id": scene.scene_id, "related_group": group_id,
                "split": "validation" if assignments[scene.scene_id] == "val" else assignments[scene.scene_id],
                "geo_bounds": list(scene.geo_bounds), "catalog_id": scene.catalog_id,
                "pre_catalog_id": before.get("metadata", {}).get("catalog_id"),
                "disaster_type": scene.disaster_type,
                "eligible_buildings": len(scene.candidates),
                "is_midterm_scene": scene.scene_id in pilots,
                "is_midterm_related_group": pilot_group,
            })
    return scenes, sorted(scene_rows, key=lambda row: row["scene_id"]), chosen, repairs


def legacy_overlap(manifest_dir, scene_rows, rows):
    """Audit old training/model-selection exposure, without reading predictions."""
    legacy = Path(manifest_dir)
    if not (legacy / "train.jsonl").is_file():
        return {"legacy_manifests_present": False}
    groups = {row["scene_id"]: row["related_group"] for row in scene_rows}
    old = {"train": read_rows(legacy / "train.jsonl"),
           "validation": read_rows(legacy / "val.jsonl"),
           "test": read_rows(legacy / "test.jsonl")}
    details = {}
    incompatible = False
    for new_split in ("validation", "test"):
        new_ids = {row["building_id"] for row in rows[new_split]}
        new_groups = {groups[row["scene_id"]] for row in rows[new_split]}
        details[new_split] = {}
        for old_split, records in old.items():
            old_groups = {groups[row["scene_id"]] for row in records}
            details[new_split][f"old_{old_split}"] = {
                "same_buildings": len(new_ids & {row["building_id"] for row in records}),
                "same_related_groups": len(new_groups & old_groups),
                "new_buildings_in_exposed_groups": sum(groups[row["scene_id"]] in old_groups for row in rows[new_split]),
            }
            if old_split in ("train", "validation") and new_groups & old_groups:
                incompatible = True
    return {"legacy_manifests_present": True, "legacy_seed": 346,
            "legacy_checkpoint_compatible": not incompatible,
            "retraining_required": incompatible, "overlap": details,
            "legacy_test_results_status": "exploratory; not canonical shared evaluation"}


def generate(root, out, crop_dir, pilot_path, legacy_dir, seed=345, plan_only=False):
    scenes, scene_rows, chosen, repairs = build_plan(root, pilot_path, seed)
    summary = {"eligible_scenes": len(scenes), "related_scene_groups": len({r["related_group"] for r in scene_rows}),
               "scene_counts": dict(Counter(r["split"] for r in scene_rows)),
               "selected_counts": {s: dict(Counter(c.true_label for c in cs)) for s, cs in chosen.items()},
               "capacity_repairs": repairs}
    if plan_only:
        return summary
    out, crop_dir = Path(out), Path(crop_dir)
    if (out / "split_config.json").exists():
        raise ValueError("Canonical split already exists; verify it or regenerate into a new directory")
    out.mkdir(parents=True, exist_ok=True)
    crop_dir.mkdir(parents=True, exist_ok=True)
    rows, crop_hashes = {}, []
    for split, candidates in chosen.items():
        rows[split] = []
        for index, candidate in enumerate(candidates, 1):
            pre, post = write_candidate_crops(candidate, crop_dir)
            row = {"manifest_id": MANIFEST_ID, "building_id": candidate.building_id,
                   "scene_id": candidate.building_id.split(":", 1)[0],
                   "disaster_type": candidate.disaster_type, "true_label": candidate.true_label,
                   "split": split, "pre_image": Path(os.path.relpath(crop_dir / pre, out)).as_posix(),
                   "post_image": Path(os.path.relpath(crop_dir / post, out)).as_posix()}
            rows[split].append(row)
            hashes = {"building_id": candidate.building_id}
            for key in ("pre_image", "post_image"):
                image_path = out / row[key]
                with Image.open(image_path) as image:
                    hashes[f"{key}_rgb_sha256"] = hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()
                hashes[f"{key}_png_sha256"] = file_sha256(image_path)
            crop_hashes.append(hashes)
            if index % 500 == 0:
                print(f"Generated {index}/{len(candidates)} {split} crop pairs", flush=True)
        write_rows(out / f"{split}.jsonl", rows[split])
    fallback = []
    for index, label in enumerate(DAMAGE_LABELS):
        fallback.extend(random.Random(seed + 100 + index).sample(
            [row for row in rows["test"] if row["true_label"] == label], 50))
    fallback.sort(key=lambda row: row["building_id"])
    write_text_lf(out / "test_200_ids.txt", "".join(row["building_id"] + "\n" for row in fallback))
    write_rows(out / "test_200.jsonl", fallback)
    write_rows(out / "scene_groups.jsonl", scene_rows)
    write_rows(out / "crop_hashes.jsonl", sorted(crop_hashes, key=lambda row: row["building_id"]))
    write_json(out / "checkpoint_compatibility.json", legacy_overlap(legacy_dir, scene_rows, rows))
    config = {
        **summary, "manifest_id": MANIFEST_ID, "seed": seed, "label_order": list(DAMAGE_LABELS),
        "active_test_size": None,
        "active_test_selection_file": "evaluation_selection.json",
        "test_size_decision": "pending Rayaan's Qwen training-only runtime benchmark; no test evaluation permitted",
        "test_building_ids_sha256": ids_sha256(row["building_id"] for row in rows["test"]),
        "test_200_building_ids_sha256": ids_sha256(row["building_id"] for row in fallback),
        "test_id_checksum_algorithm": "SHA-256 over lexicographically sorted IDs, UTF-8, each ID including last terminated by LF",
        "sampling": {"group_probabilities": {"train": 0.6, "validation": 0.2, "test": 0.2},
                     "per_class": COUNTS, "max_per_scene_per_class": CAPS,
                     "selection_seeds": {"train": seed + 1, "validation": seed + 2, "test": seed + 3},
                     "validation_test_disaster_minimum_per_class_where_available": 5,
                     "fallback_seeds_by_label": {label: seed + 100 + i for i, label in enumerate(DAMAGE_LABELS)},
                     "method": "seeded whole-group draw with deterministic quota repair; class-stratified scene round robin; fixed fallback subset",
                     "capacity_repair_policy": "move smallest non-midterm donor group by scene count, eligible-building count, then seeded hash; donor retains all class quotas; no model outputs"},
        "crop": {"size": 256, "padding": 24, "minimum_target_side": 24,
                 "mode": "RGB", "marker": "yellow bounding rectangle width 3", "pillow_version": pillow_version,
                 "generator": "disaster_model.xbd.write_candidate_crops"},
        "grouping": {"method": "connected components of overlapping/nearby labeled geographic bounds",
                     "margin_degrees": MARGIN,
                     "catalog_policy": "record pre/post catalog IDs; shared catalog alone is not proof of overlapping tiles",
                     "limitation": "labeled polygon bounds approximate footprints; unlabeled imagery overlap is not proven absent"},
        "midterm_scenes_forced_to_train": sorted(midterm_ids(pilot_path)),
        "class_counts": {split: dict(Counter(row["true_label"] for row in records)) for split, records in {**rows, "test_200": fallback}.items()},
        "disaster_counts": {split: dict(Counter(row["disaster_type"] for row in records)) for split, records in {**rows, "test_200": fallback}.items()},
        "generation_command": ".venv/bin/python scripts/prepare_shared_split.py --xbd-root data/raw/train --seed 345",
        "source": "xBD training archive; post-disaster building labels",
        "source_annotation_sha256": {p.name: file_sha256(p) for p in sorted((Path(root) / "labels").glob("*.json"))},
    }
    config["manifest_file_sha256"] = {p.name: file_sha256(p) for p in sorted(out.glob("*.jsonl"))}
    config["manifest_file_sha256"]["test_200_ids.txt"] = file_sha256(out / "test_200_ids.txt")
    write_json(out / "split_config.json", config)
    return config


def verify(out, check_crops=True):
    """Check actual geographic relations, exclusion groups, hashes and membership."""
    out = Path(out)
    config = json.loads((out / "split_config.json").read_text())
    if config["seed"] != 345 or config["manifest_id"] != MANIFEST_ID:
        raise ValueError("Wrong canonical identifier or seed")
    tables = {split: read_rows(out / f"{split}.jsonl") for split in SPLITS}
    scenes = read_rows(out / "scene_groups.jsonl")
    by_scene = {row["scene_id"]: row for row in scenes}
    if len(by_scene) != len(scenes):
        raise ValueError("Duplicate scene assignments")
    groups = defaultdict(set)
    pilot_groups = set()
    pilots = set(config["midterm_scenes_forced_to_train"])
    for scene in scenes:
        groups[scene["related_group"]].add(scene["split"])
        if scene["scene_id"] in pilots:
            pilot_groups.add(scene["related_group"])
    if pilots - by_scene.keys() or any(len(splits) != 1 for splits in groups.values()):
        raise ValueError("Missing pilot or related group crosses splits")
    for scene in scenes:
        is_pilot_group = scene["related_group"] in pilot_groups
        if scene["is_midterm_scene"] != (scene["scene_id"] in pilots):
            raise ValueError("Incorrect midterm scene flag")
        if scene["is_midterm_related_group"] != is_pilot_group:
            raise ValueError("Incorrect midterm group flag")
        if is_pilot_group and scene["split"] != "train":
            raise ValueError("Midterm related scene is not train-only")
    relations = 0
    for index, first in enumerate(scenes):
        a = first["geo_bounds"]
        for second in scenes[index + 1:]:
            b = second["geo_bounds"]
            if a[0] <= b[2] + MARGIN and b[0] <= a[2] + MARGIN and a[1] <= b[3] + MARGIN and b[1] <= a[3] + MARGIN:
                relations += 1
                if first["related_group"] != second["related_group"] or first["split"] != second["split"]:
                    raise ValueError("Detected geographic relation crosses groups or splits")
    all_ids = set()
    for split, rows in tables.items():
        if Counter(row["true_label"] for row in rows) != Counter(dict.fromkeys(DAMAGE_LABELS, COUNTS[split])):
            raise ValueError(f"Wrong {split} class counts")
        if [r["building_id"] for r in rows] != sorted(r["building_id"] for r in rows):
            raise ValueError("Building records are not ordered")
        for row in rows:
            if row["building_id"] in all_ids or row["split"] != split or row["manifest_id"] != MANIFEST_ID:
                raise ValueError("Duplicate ID or wrong split/identifier")
            all_ids.add(row["building_id"])
            if row["building_id"].split(":", 1)[0] != row["scene_id"] or by_scene[row["scene_id"]]["split"] != split:
                raise ValueError("Building disagrees with scene assignment")
            for key in ("pre_image", "post_image"):
                if Path(row[key]).is_absolute():
                    raise ValueError("Crop path must be relative")
    test = {row["building_id"]: row for row in tables["test"]}
    fallback = (out / "test_200_ids.txt").read_text().splitlines()
    if len(fallback) != 200 or len(set(fallback)) != 200 or fallback != sorted(fallback) or set(fallback) - test.keys():
        raise ValueError("Invalid fixed fallback membership/order")
    if Counter(test[i]["true_label"] for i in fallback) != Counter(dict.fromkeys(DAMAGE_LABELS, 50)):
        raise ValueError("Fallback is not class balanced")
    if read_rows(out / "test_200.jsonl") != [test[i] for i in fallback]:
        raise ValueError("Fallback convenience manifest differs from fixed IDs")
    if ids_sha256(test) != config["test_building_ids_sha256"] or ids_sha256(fallback) != config["test_200_building_ids_sha256"]:
        raise ValueError("Test ID checksum mismatch")
    for name, digest in config["manifest_file_sha256"].items():
        if file_sha256(out / name) != digest:
            raise ValueError(f"Manifest checksum mismatch: {name}")
    if check_crops:
        hashes = {row["building_id"]: row for row in read_rows(out / "crop_hashes.jsonl")}
        if set(hashes) != all_ids:
            raise ValueError("Crop hash coverage mismatch")
        for rows in tables.values():
            for row in rows:
                for key in ("pre_image", "post_image"):
                    path = out / row[key]
                    with Image.open(path) as image:
                        if image.size != (256, 256) or image.mode != "RGB":
                            raise ValueError("Wrong crop dimensions or mode")
                        rgb = hashlib.sha256(image.tobytes()).hexdigest()
                    if rgb != hashes[row["building_id"]][f"{key}_rgb_sha256"] or file_sha256(path) != hashes[row["building_id"]][f"{key}_png_sha256"]:
                        raise ValueError(f"Crop checksum mismatch: {path}")
    return {"verified_buildings": len(all_ids), "verified_scenes": len(scenes),
            "verified_related_groups": len(groups), "verified_geographic_pairs": relations,
            "midterm_scenes": len(pilots), "midterm_related_scenes_train_only": sum(s["related_group"] in pilot_groups for s in scenes),
            "400_test_id_sha256": ids_sha256(test), "200_test_id_sha256": ids_sha256(fallback),
            "all_crop_hashes_verified": check_crops}


def regenerate_crops(root, out):
    """Restore ignored images from committed manifests without resampling IDs."""
    root, out = Path(root), Path(out)
    config = json.loads((out / "split_config.json").read_text())
    verify(out, check_crops=False)
    for name, expected in config["source_annotation_sha256"].items():
        if file_sha256(root / "labels" / name) != expected:
            raise ValueError(f"Source annotation differs from canonical archive: {name}")
    candidates = {candidate.building_id: candidate for scene in load_scenes(root) for candidate in scene.candidates}
    hashes = {row["building_id"]: row for row in read_rows(out / "crop_hashes.jsonl")}
    for split in SPLITS:
        rows = read_rows(out / f"{split}.jsonl")
        for index, row in enumerate(rows, 1):
            before, after = out / row["pre_image"], out / row["post_image"]
            if before.parent != after.parent:
                raise ValueError("Pre/post crop output directories differ")
            expected = hashes[row["building_id"]]
            if all(path.is_file() and file_sha256(path) == expected[f"{key}_png_sha256"]
                   for key, path in (("pre_image", before), ("post_image", after))):
                continue
            names = write_candidate_crops(candidates[row["building_id"]], before.parent)
            if names != (before.name, after.name):
                raise ValueError("Generated crop names disagree with canonical manifest")
            if index % 500 == 0:
                print(f"Restored {index}/{len(rows)} {split} crop pairs", flush=True)
    return verify(out)
