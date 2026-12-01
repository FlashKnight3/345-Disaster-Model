"""Evaluate both saved specialist checkpoints once on the shared held-out set."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader

from disaster_model.conditions import DAMAGE_LABELS
from disaster_model.evaluation_policy import require_test_selection, require_checkpoint_provenance
from disaster_model.specialist import PairedCropDataset, PairedResNet18, parameter_counts
from disaster_model.specialist_metrics import classification_metrics
from disaster_model.shared_split import ids_sha256


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def choose_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def evaluate_one(checkpoint_path: Path, dataset: PairedCropDataset,
                 batch_size: int, device: torch.device, canonical: dict) -> tuple[list[dict], dict]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    require_checkpoint_provenance(checkpoint["config"], canonical)
    stage = checkpoint["stage"]
    checkpoint_digest = sha256(checkpoint_path)
    if stage not in {"head", "fine_tune"} or checkpoint["config"]["smoke_test"]:
        raise ValueError(f"Not a complete specialist checkpoint: {checkpoint_path}")
    if checkpoint["config"]["label_order"] != list(DAMAGE_LABELS):
        raise ValueError("Checkpoint label order differs from evaluator")
    model = PairedResNet18(pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.set_stage(stage)
    counts = parameter_counts(model)
    model.to(device).eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    predictions = []
    started = time.perf_counter()
    with torch.inference_mode():
        for pre, post, _ in loader:
            logits = model(pre.to(device), post.to(device))
            probabilities = torch.softmax(logits.float(), dim=1).cpu().tolist()
            predictions.extend(probabilities)
    if len(predictions) != len(dataset.rows):
        raise RuntimeError("Prediction count does not match manifest")
    rows = []
    truths, guesses = [], []
    for source, probabilities in zip(dataset.rows, predictions):
        guess = max(range(4), key=lambda index: probabilities[index])
        truth = DAMAGE_LABELS.index(source["true_label"])
        truths.append(truth)
        guesses.append(guess)
        rows.append({
            "manifest_id": canonical["manifest_id"],
            "model_id": f"paired_resnet18_{stage}",
            "checkpoint_sha256": checkpoint_digest,
            "predicted_choice": "ABCD"[guess],
            "building_id": source["building_id"],
            "scene_id": source["scene_id"],
            "disaster_type": source["disaster_type"],
            "split": source["split"],
            "true_label": source["true_label"],
            "predicted_label": DAMAGE_LABELS[guess],
            "confidence": probabilities[guess],
            "p_no_damage": probabilities[0],
            "p_minor_damage": probabilities[1],
            "p_major_damage": probabilities[2],
            "p_destroyed": probabilities[3],
        })
    metrics = classification_metrics(truths, guesses)
    by_disaster = defaultdict(lambda: ([], []))
    for row, truth, guess in zip(rows, truths, guesses):
        by_disaster[row["disaster_type"]][0].append(truth)
        by_disaster[row["disaster_type"]][1].append(guess)
    metrics.update({
        "manifest_id": canonical["manifest_id"],
        "test_manifest_sha256": sha256(dataset.manifest),
        "test_building_ids_sha256": ids_sha256(row["building_id"] for row in rows),
        "train_manifest_sha256": checkpoint["config"]["train_manifest_sha256"],
        "val_manifest_sha256": checkpoint["config"]["val_manifest_sha256"],
        "class_counts": {label: sum(row["true_label"] == label for row in rows) for label in DAMAGE_LABELS},
        "stage": stage,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_digest,
        "checkpoint_epoch": checkpoint["epoch"],
        "checkpoint_best_val_macro_f1": checkpoint["val_macro_f1"],
        "parameter_counts": counts,
        "seconds": time.perf_counter() - started,
        "device": str(device),
        "by_disaster_type": {
            name: classification_metrics(pair[0], pair[1])
            for name, pair in sorted(by_disaster.items())
        },
        "confidence_note": "Four-class softmax of classifier logits; not calibrated correctness probability",
    })
    return rows, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, default=Path("manifests/xbd_shared_v1/test.jsonl"))
    parser.add_argument("--head-checkpoint", type=Path, default=Path("results/xbd_shared_v1/head_best.pt"))
    parser.add_argument("--fine-checkpoint", type=Path, default=Path("results/xbd_shared_v1/fine_tune_best.pt"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/xbd_shared_v1"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    try:
        canonical, selection = require_test_selection(args.test.parent, args.test)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    dataset = PairedCropDataset(args.test)
    if any(row["split"] != "test" for row in dataset.rows):
        parser.error("Evaluation manifest must contain only held-out test rows")
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    names = ("head", "fine_tune")
    outputs = [args.output / f"{name}_{kind}" for name in names for kind in ("predictions.csv", "metrics.json")]
    outputs.append(args.output / "comparison.json")
    if any(path.exists() for path in outputs):
        parser.error("Evaluation outputs already exist; use a new output directory")
    # Check BOTH checkpoints before either model sees the selected test images.
    for expected_stage, checkpoint_path in zip(names, (args.head_checkpoint, args.fine_checkpoint)):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        require_checkpoint_provenance(checkpoint["config"], canonical)
        if checkpoint["stage"] != expected_stage or checkpoint["config"]["smoke_test"]:
            parser.error(f"Invalid complete {expected_stage} checkpoint: {checkpoint_path}")
    device = choose_device(args.device)
    comparison = {
        "manifest_id": canonical["manifest_id"],
        "active_test_size": selection["active_test_size"],
        "active_test_ids_sha256": selection["active_test_ids_sha256"],
        "test_manifest": str(args.test),
        "test_manifest_sha256": sha256(args.test),
        "test_building_count": len(dataset),
        "label_order": list(DAMAGE_LABELS),
        "models": {},
    }
    for name, checkpoint_path in zip(names, (args.head_checkpoint, args.fine_checkpoint)):
        rows, metrics = evaluate_one(checkpoint_path, dataset, args.batch_size, device, canonical)
        if metrics["stage"] != name:
            raise ValueError(f"Wrong stage in {checkpoint_path}")
        with (args.output / f"{name}_predictions.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        (args.output / f"{name}_metrics.json").write_text(
            json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
        )
        comparison["models"][name] = {
            "macro_f1": metrics["macro_f1"],
            "accuracy": metrics["accuracy"],
            "checkpoint_sha256": metrics["checkpoint_sha256"],
            "checkpoint_epoch": metrics["checkpoint_epoch"],
        }
        print(f"{name}: n={metrics['n']} accuracy={metrics['accuracy']:.3f} "
              f"macro-F1={metrics['macro_f1']:.3f}", flush=True)
    (args.output / "comparison.json").write_text(
        json.dumps(comparison, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved paired results in {args.output}")


if __name__ == "__main__":
    main()
