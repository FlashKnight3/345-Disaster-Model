"""Prevent accidental shared-test use before runtime selection or with old models."""

import hashlib
import json
from pathlib import Path


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_training_config(train, validation, manifest_dir):
    manifest_dir = Path(manifest_dir)
    config = json.loads((manifest_dir / "split_config.json").read_text())
    expected = config["manifest_file_sha256"]
    if sha256(train) != expected["train.jsonl"] or sha256(validation) != expected["validation.jsonl"]:
        raise ValueError("Training/model selection must use the canonical xbd_shared_v1 manifests")
    return config


def require_test_selection(manifest_dir, test_manifest):
    manifest_dir = Path(manifest_dir)
    config = json.loads((manifest_dir / "split_config.json").read_text())
    selection_path = manifest_dir / "evaluation_selection.json"
    if not selection_path.is_file():
        raise ValueError("Shared test evaluation is locked: record Rayaan's training-only runtime decision in evaluation_selection.json first")
    selection = json.loads(selection_path.read_text())
    size = selection.get("active_test_size")
    if (selection.get("manifest_id") != config["manifest_id"] or size not in (200, 400)
            or selection.get("decision_basis") != "training_only_runtime"
            or not selection.get("benchmark_reference")):
        raise ValueError("Invalid shared runtime selection record")
    name = "test.jsonl" if size == 400 else "test_200.jsonl"
    checksum_key = "test_building_ids_sha256" if size == 400 else "test_200_building_ids_sha256"
    if selection.get("active_test_ids_sha256") != config[checksum_key]:
        raise ValueError("Selection record refers to a different candidate test set")
    if sha256(test_manifest) != config["manifest_file_sha256"][name]:
        raise ValueError(f"Both projects must evaluate the selected {size}-building manifest {name}")
    return config, selection


def require_checkpoint_provenance(checkpoint_config, canonical_config):
    expected = canonical_config["manifest_file_sha256"]
    if (checkpoint_config.get("manifest_id") != canonical_config["manifest_id"]
            or checkpoint_config.get("train_manifest_sha256") != expected["train.jsonl"]
            or checkpoint_config.get("val_manifest_sha256") != expected["validation.jsonl"]):
        raise ValueError("Checkpoint is incompatible with the canonical split; retrain on xbd_shared_v1")
