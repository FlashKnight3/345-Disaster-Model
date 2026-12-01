"""Run one live paired-image prediction from a prepared xBD manifest."""

import argparse
import json
from pathlib import Path
import time

import torch

from disaster_model.conditions import DAMAGE_LABELS
from disaster_model.evaluation_policy import require_checkpoint_provenance, require_test_selection
from disaster_model.specialist import PairedCropDataset, PairedResNet18


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("results/xbd_shared_v1/fine_tune_best.pt"))
    parser.add_argument("--manifest", type=Path, default=Path("manifests/xbd_shared_v1/train.jsonl"))
    parser.add_argument("--index", type=int, default=0, help="Fixed example index for the recitation demo")
    parser.add_argument("--building-id", help="Choose an exact building instead of --index")
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    args = parser.parse_args()
    dataset = PairedCropDataset(args.manifest)
    if args.building_id:
        matches = [i for i, row in enumerate(dataset.rows) if row["building_id"] == args.building_id]
        if not matches:
            parser.error("Building ID is not in the manifest")
        index = matches[0]
    else:
        index = args.index
    if not 0 <= index < len(dataset):
        parser.error(f"--index must be between 0 and {len(dataset) - 1}")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint["config"]["label_order"] != list(DAMAGE_LABELS):
        raise ValueError("Checkpoint label order is incompatible")
    canonical = json.loads((args.manifest.parent / "split_config.json").read_text())
    require_checkpoint_provenance(checkpoint["config"], canonical)
    if dataset.rows[index]["split"] == "test":
        require_test_selection(args.manifest.parent, args.manifest)
    model = PairedResNet18(pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.set_stage(checkpoint["stage"])
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device).eval()
    pre, post, _ = dataset[index]
    started = time.perf_counter()
    with torch.inference_mode():
        logits = model(pre.unsqueeze(0).to(device), post.unsqueeze(0).to(device))[0]
        probabilities = torch.softmax(logits.float(), dim=0).cpu().tolist()
    choice = max(range(4), key=lambda i: probabilities[i])
    row = dataset.rows[index]
    print(json.dumps({
        "building_id": row["building_id"],
        "scene_id": row["scene_id"],
        "true_label": row["true_label"],
        "predicted_label": DAMAGE_LABELS[choice],
        "four_class_softmax": dict(zip(DAMAGE_LABELS, probabilities)),
        "model_stage": checkpoint["stage"],
        "device": device,
        "inference_seconds": round(time.perf_counter() - started, 3),
    }, indent=2))


if __name__ == "__main__":
    main()
