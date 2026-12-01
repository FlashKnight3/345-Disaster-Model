"""Deterministic, scene-separated xBD splits for the paired-image classifier."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random

from .conditions import DAMAGE_LABELS
from .xbd import Candidate, _candidates, polygon_bounds, write_candidate_crops


@dataclass(frozen=True)
class Scene:
    scene_id: str
    disaster_type: str | None
    catalog_id: str | None
    geo_bounds: tuple[float, float, float, float]
    candidates: tuple[Candidate, ...]


def scene_id(candidate: Candidate) -> str:
    return candidate.building_id.split(":", 1)[0]


def _geo_bounds(label_path: Path) -> tuple[float, float, float, float]:
    annotation = json.loads(label_path.read_text(encoding="utf-8"))
    bounds = []
    for feature in annotation.get("features", {}).get("lng_lat", []):
        try:
            bounds.append(polygon_bounds(feature["wkt"]))
        except (KeyError, ValueError):
            continue
    if not bounds:
        raise ValueError(f"No usable geographic polygons: {label_path}")
    return (
        min(b[0] for b in bounds), min(b[1] for b in bounds),
        max(b[2] for b in bounds), max(b[3] for b in bounds),
    )


def load_scenes(xbd_root: Path, crop_size: int = 256, padding: int = 24) -> list[Scene]:
    """Reuse the midterm eligibility rules, then add scene and geospatial metadata."""
    by_scene: dict[str, list[Candidate]] = defaultdict(list)
    for candidate in _candidates(xbd_root, crop_size, padding):
        by_scene[scene_id(candidate)].append(candidate)
    scenes = []
    for identifier, candidates in sorted(by_scene.items()):
        label_path = xbd_root / "labels" / f"{identifier}_post_disaster.json"
        annotation = json.loads(label_path.read_text(encoding="utf-8"))
        scenes.append(Scene(
            scene_id=identifier,
            disaster_type=candidates[0].disaster_type,
            catalog_id=annotation.get("metadata", {}).get("catalog_id"),
            geo_bounds=_geo_bounds(label_path),
            candidates=tuple(candidates),
        ))
    return scenes


def related_scene_groups(scenes: list[Scene], margin_degrees: float = 0.0002) -> list[list[Scene]]:
    """Keep scenes whose labeled geographic extents overlap or nearly touch together.

    The geographic bounds approximate scene footprint using annotated buildings.
    They cannot prove that other tiles do not overlap, but do catch related tiles
    with nearby labeled buildings. This check also crosses disaster names.
    """
    parent = list(range(len(scenes)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, first in enumerate(scenes):
        a = first.geo_bounds
        for j in range(i + 1, len(scenes)):
            b = scenes[j].geo_bounds
            if (a[0] <= b[2] + margin_degrees and b[0] <= a[2] + margin_degrees
                    and a[1] <= b[3] + margin_degrees and b[1] <= a[3] + margin_degrees):
                ri, rj = root(i), root(j)
                if ri != rj:
                    parent[rj] = ri

    groups: dict[int, list[Scene]] = defaultdict(list)
    for i, scene in enumerate(scenes):
        groups[root(i)].append(scene)
    return sorted(groups.values(), key=lambda group: group[0].scene_id)


def assign_splits(
    groups: list[list[Scene]], seed: int = 345,
    pilot_scenes: frozenset[str] = frozenset(),
) -> dict[str, str]:
    """Assign whole related-scene groups, using a fixed 60/20/20 draw."""
    rng = random.Random(seed)
    shuffled = groups.copy()
    rng.shuffle(shuffled)
    assignment = {}
    for group in shuffled:
        draw = rng.random()
        split = "train" if draw < 0.6 else "val" if draw < 0.8 else "test"
        if any(scene.scene_id in pilot_scenes for scene in group):
            split = "train"
        for scene in group:
            assignment[scene.scene_id] = split
    return assignment


def select_balanced(
    scenes: list[Scene], assignment: dict[str, str], split: str,
    per_class: int, max_per_scene: int, seed: int,
    min_per_disaster: int = 0,
) -> list[Candidate]:
    """Sample each class across many scenes, without changing split assignments."""
    rng = random.Random(seed)
    selected = []
    for label in DAMAGE_LABELS:
        by_scene: dict[str, list[Candidate]] = defaultdict(list)
        scene_disaster = {}
        for scene in scenes:
            if assignment[scene.scene_id] == split:
                scene_disaster[scene.scene_id] = scene.disaster_type
                by_scene[scene.scene_id].extend(
                    candidate for candidate in scene.candidates if candidate.true_label == label
                )
        identifiers = sorted(by_scene)
        rng.shuffle(identifiers)
        for identifier in identifiers:
            rng.shuffle(by_scene[identifier])
        picked = []
        used = set()
        scene_counts: Counter[str] = Counter()

        def take(identifier: str, index: int) -> bool:
            candidates = by_scene[identifier]
            if index >= len(candidates) or scene_counts[identifier] >= max_per_scene:
                return False
            candidate = candidates[index]
            if candidate.building_id in used:
                return False
            picked.append(candidate)
            used.add(candidate.building_id)
            scene_counts[identifier] += 1
            return True

        if min_per_disaster:
            for disaster in sorted({scene_disaster[i] for i in identifiers if by_scene[i]}):
                disaster_scenes = [i for i in identifiers if by_scene[i] and scene_disaster[i] == disaster]
                count = 0
                for index in range(max_per_scene):
                    for identifier in disaster_scenes:
                        if count < min_per_disaster and len(picked) < per_class:
                            count += take(identifier, index)
                    if count >= min_per_disaster:
                        break
        for index in range(max_per_scene):
            for identifier in identifiers:
                if len(picked) == per_class:
                    break
                take(identifier, index)
            if len(picked) == per_class:
                break
        if len(picked) != per_class:
            raise ValueError(
                f"{split}: need {per_class} {label} buildings with at most "
                f"{max_per_scene} per scene; found {len(picked)}"
            )
        selected.extend(picked)
    return sorted(selected, key=lambda candidate: candidate.building_id)


def plan_split(
    xbd_root: Path, seed: int = 345, train_per_class: int = 1000,
    val_per_class: int = 100, test_per_class: int = 100,
    pilot_scenes: frozenset[str] = frozenset(),
) -> tuple[list[Scene], list[list[Scene]], dict[str, str], dict[str, list[Candidate]]]:
    scenes = load_scenes(xbd_root)
    groups = related_scene_groups(scenes)
    assignment = assign_splits(groups, seed, pilot_scenes)
    chosen = {
        "train": select_balanced(scenes, assignment, "train", train_per_class, 20, seed + 1),
        "val": select_balanced(scenes, assignment, "val", val_per_class, 3, seed + 2, 5),
        "test": select_balanced(scenes, assignment, "test", test_per_class, 2, seed + 3, 5),
    }
    return scenes, groups, assignment, chosen


def summarize_plan(scenes: list[Scene], groups: list[list[Scene]],
                   assignment: dict[str, str], chosen: dict[str, list[Candidate]]) -> dict:
    return {
        "eligible_scenes": len(scenes),
        "related_scene_groups": len(groups),
        "largest_group_scenes": max(map(len, groups)),
        "eligible_buildings": sum(len(s.candidates) for s in scenes),
        "scene_counts": dict(Counter(assignment.values())),
        "selected_counts": {
            split: dict(Counter(c.true_label for c in candidates))
            for split, candidates in chosen.items()
        },
        "selected_scene_counts": {
            split: len({scene_id(c) for c in candidates})
            for split, candidates in chosen.items()
        },
    }


def write_split_artifacts(
    scenes: list[Scene], groups: list[list[Scene]], assignment: dict[str, str],
    chosen: dict[str, list[Candidate]], manifest_dir: Path, crop_dir: Path,
    seed: int, pilot_scenes: frozenset[str],
) -> dict:
    """Write reviewable manifests and local crops without touching the midterm run."""
    manifest_dir.mkdir(parents=True, exist_ok=True)
    crop_dir.mkdir(parents=True, exist_ok=True)
    group_ids = {}
    for group in groups:
        digest = hashlib.sha256("\n".join(s.scene_id for s in group).encode()).hexdigest()[:12]
        group_ids.update({s.scene_id: digest for s in group})
    scene_rows = [{
        "scene_id": scene.scene_id,
        "disaster_type": scene.disaster_type,
        "catalog_id": scene.catalog_id,
        "geo_bounds": scene.geo_bounds,
        "related_group": group_ids[scene.scene_id],
        "eligible_buildings": len(scene.candidates),
        "split": assignment[scene.scene_id],
    } for scene in scenes]
    scene_path = manifest_dir / "scene_splits.jsonl"
    scene_path.write_text("".join(json.dumps(row) + "\n" for row in scene_rows), encoding="utf-8")

    records = {}
    for split, candidates in chosen.items():
        rows = []
        for index, candidate in enumerate(candidates, start=1):
            pre_name, post_name = write_candidate_crops(candidate, crop_dir)
            rows.append({
                "building_id": candidate.building_id,
                "scene_id": scene_id(candidate),
                "disaster_type": candidate.disaster_type,
                "pre_image": os.path.relpath(crop_dir / pre_name, manifest_dir),
                "post_image": os.path.relpath(crop_dir / post_name, manifest_dir),
                "true_label": candidate.true_label,
                "split": split,
            })
            if index % 500 == 0:
                print(f"Wrote {index}/{len(candidates)} {split} crops", flush=True)
        records[split] = rows
        (manifest_dir / f"{split}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )

    # The 200-building fallback is an exact class-balanced subset of test.jsonl.
    fallback = []
    for label in DAMAGE_LABELS:
        rows = [row for row in records["test"] if row["true_label"] == label]
        fallback.extend(random.Random(seed + DAMAGE_LABELS.index(label) + 100).sample(rows, 50))
    fallback.sort(key=lambda row: row["building_id"])
    (manifest_dir / "test_200.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in fallback), encoding="utf-8"
    )
    summary = summarize_plan(scenes, groups, assignment, chosen)
    summary.update({
        "seed": seed,
        "crop_size": 256,
        "padding": 24,
        "scene_relation_margin_degrees": 0.0002,
        "midterm_scenes_forced_to_train": sorted(pilot_scenes),
        "source": "xBD training archive; labels from post-disaster building annotations",
        "fallback_test_buildings": len(fallback),
        "test_building_ids_sha256": hashlib.sha256(
            "\n".join(row["building_id"] for row in records["test"]).encode()
        ).hexdigest(),
    })
    (manifest_dir / "split_config.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary
