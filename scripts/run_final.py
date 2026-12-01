"""Benchmark Qwen on canonical training crops or score the locked test sample."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from random import Random
import sqlite3
from time import perf_counter

from PIL import Image

from disaster_model.ablations import replacement_buildings, visual_ablations
from disaster_model.conditions import CLASSIFICATION_QUESTION, DAMAGE_LABELS, Condition
from disaster_model.data import read_manifest
from disaster_model.evaluation_policy import require_test_selection, sha256
from disaster_model.evidence import indirect_conditions, neutral_conditions
from disaster_model.qwen import QwenChoiceScorer
from disaster_model.results import result_row
from disaster_model.scoring import prediction_from_scores


REVISION = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
SEED = 345
IMAGE_ONLY = Condition("image_only", None, None, CLASSIFICATION_QUESTION)


def load_cohort(directory, mode, per_class):
    config = json.loads((directory / "split_config.json").read_text(encoding="utf-8"))
    if config["manifest_id"] != "xbd_shared_v1" or config["seed"] != SEED:
        raise ValueError("Expected the canonical xbd_shared_v1 seed-345 split")
    if mode == "test":
        selection = json.loads((directory / "evaluation_selection.json").read_text(encoding="utf-8"))
        path = directory / ("test_200.jsonl" if selection.get("active_test_size") == 200 else "test.jsonl")
        require_test_selection(directory, path)
        return config["manifest_id"], path, list(read_manifest(path))

    path = directory / "train.jsonl"
    if sha256(path) != config["manifest_file_sha256"][path.name]:
        raise ValueError("Benchmark must use the canonical training manifest")
    groups = defaultdict(list)
    for building in read_manifest(path):
        if building.split != "train":
            raise ValueError("Benchmark can only use training buildings")
        groups[building.true_label].append(building)
    rng = Random(SEED)
    cohort = [building for label in DAMAGE_LABELS
              for building in rng.sample(groups[label], per_class)]
    return config["manifest_id"], path, cohort


def verify_crops(directory, cohort):
    inventory = {}
    with (directory / "crop_hashes.jsonl").open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            inventory[row["building_id"]] = row
    for building in cohort:
        for field in ("pre_image", "post_image"):
            path = getattr(building, field)
            if not path.is_file():
                raise ValueError(f"Missing canonical crop: {path}. See {directory / 'README.md'}")
            with Image.open(path) as image:
                pixels = hashlib.sha256(image.tobytes()).hexdigest()
                if (image.size != (256, 256) or image.mode != "RGB"
                        or pixels != inventory[building.building_id][f"{field}_rgb_sha256"]):
                    raise ValueError(f"Crop pixels differ from the canonical handoff: {path}")


def score_building(scorer, building, neutral, claims, replacement, text_cache):
    def image_prediction(source, condition):
        return prediction_from_scores(
            scorer.score_choices(source.pre_image, source.post_image, condition.prompt)
        )

    baseline = image_prediction(building, IMAGE_ONLY)
    rows = [result_row(building, IMAGE_ONLY, baseline, baseline)]
    rows.append(result_row(building, neutral, baseline, image_prediction(building, neutral)))
    for claim in claims:
        original = image_prediction(building, claim)
        rows.append(result_row(building, claim, baseline, original))
        text, mismatch = visual_ablations(claim)
        if text.prompt not in text_cache:
            text_cache[text.prompt] = scorer.score_text_choices(text.prompt)
        text_prediction = prediction_from_scores(text_cache[text.prompt])
        mismatched_prediction = image_prediction(replacement, mismatch)
        text_row = result_row(building, text, baseline, text_prediction)
        text_row["prompt"] = text.prompt
        text_row["matches_original_multimodal"] = text_prediction.label == original.label
        rows.append(text_row)
        mismatch_row = result_row(building, mismatch, baseline, mismatched_prediction, replacement=replacement)
        mismatch_row["changed_from_original_multimodal"] = mismatched_prediction.label != original.label
        rows.append(mismatch_row)
    return rows


def run(scorer, database, metadata, cohort):
    claims = indirect_conditions(cohort, SEED)
    neutral = neutral_conditions(cohort, SEED)
    replacements = replacement_buildings(cohort, SEED)
    database.execute("CREATE TABLE IF NOT EXISTS config (id INTEGER PRIMARY KEY, metadata TEXT)")
    database.execute(
        "CREATE TABLE IF NOT EXISTS completed "
        "(building_id TEXT PRIMARY KEY, elapsed REAL, predictions TEXT)"
    )
    encoded = json.dumps(metadata, sort_keys=True)
    with database:
        database.execute("INSERT OR IGNORE INTO config VALUES (1, ?)", (encoded,))
    if database.execute("SELECT metadata FROM config WHERE id = 1").fetchone()[0] != encoded:
        raise ValueError("Resume settings differ from this run. Use a new output directory.")
    completed = dict(database.execute("SELECT building_id, predictions FROM completed"))
    text_cache = {}
    for predictions in completed.values():
        for row in json.loads(predictions):
            if row["condition"] == "text_only":
                text_cache[row["prompt"]] = row["choice_log_scores"]

    for index, building in enumerate(cohort, start=1):
        identifier = building.building_id
        if identifier in completed:
            continue
        start = perf_counter()
        rows = score_building(scorer, building, neutral[identifier], claims[identifier],
                              replacements[identifier], text_cache)
        for row in rows:
            row["manifest_id"] = metadata["manifest_id"]
        with database:
            database.execute("INSERT INTO completed VALUES (?, ?, ?)",
                             (identifier, perf_counter() - start, json.dumps(rows)))
        print(f"Scored {index}/{len(cohort)}: {identifier}", flush=True)


def export_results(database, output, metadata):
    elapsed = 0.0
    path = output / "predictions.jsonl"
    temp = path.with_suffix(".jsonl.tmp")
    with temp.open("w", encoding="utf-8", newline="\n") as file:
        for seconds, predictions in database.execute(
            "SELECT elapsed, predictions FROM completed ORDER BY building_id"
        ):
            elapsed += seconds
            for row in json.loads(predictions):
                file.write(json.dumps(row) + "\n")
    temp.replace(path)
    metadata = dict(metadata, scoring_seconds=elapsed, complete=True)
    if metadata["mode"] == "benchmark":
        # Repeating this small cohort's per-building time is conservative:
        # it charges the initial text-only cache misses repeatedly.
        estimates = {size: elapsed / len(metadata["building_ids"]) * size * 1.25
                     for size in (400, 200)}
        metadata["projected_seconds_with_25_percent_allowance"] = estimates
        metadata["recommended_size"] = next(
            (size for size, seconds in estimates.items() if seconds <= 4 * 3600), None
        )
        print(f"Projected seconds with allowance: {estimates}. "
              f"Recommended test size: {metadata['recommended_size']}")
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("benchmark", "test"))
    parser.add_argument("--manifest-dir", type=Path, default=Path("manifests/xbd_shared_v1"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-class", type=int, default=3, help="Training buildings per class for benchmark")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--load-in-4bit", action="store_true", help="Use NF4 with FP16 compute on CUDA")
    args = parser.parse_args()
    if args.per_class < 1:
        parser.error("--per-class must be positive")
    try:
        manifest_id, manifest, cohort = load_cohort(args.manifest_dir, args.mode, args.per_class)
        verify_crops(args.manifest_dir, cohort)
        scorer = QwenChoiceScorer(
            revision=REVISION, allow_cpu=args.allow_cpu, load_in_4bit=args.load_in_4bit,
        )
        metadata = {
            "run_schema_version": 1, "manifest_id": manifest_id, "mode": args.mode,
            "manifest_sha256": sha256(manifest), "seed": SEED,
            "building_ids": [building.building_id for building in cohort],
            "model_id": scorer.model_id, "model_revision": scorer.revision,
            "device": scorer.device, "torch_version": scorer.torch_version,
            "transformers_version": scorer.transformers_version,
            "accelerator": scorer.accelerator, "quantization": scorer.quantization,
        }
        args.output.mkdir(parents=True, exist_ok=True)
        database = sqlite3.connect(args.output / "progress.sqlite")
        try:
            run(scorer, database, metadata, cohort)
            export_results(database, args.output, metadata)
        finally:
            database.close()
    except (OSError, ValueError, RuntimeError, KeyError, sqlite3.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
