"""Train the paired ResNet18 head or fine-tune its final residual block."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import time

import torch
from torch import nn
from torch.utils.data import DataLoader
import torchvision

from disaster_model.conditions import DAMAGE_LABELS
from disaster_model.evaluation_policy import canonical_training_config
from disaster_model.specialist import PairedCropDataset, PairedResNet18, parameter_counts
from disaster_model.specialist_metrics import classification_metrics


def choose_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_epoch(model, loader, device, criterion, optimizer=None, max_batches=None) -> dict:
    training = optimizer is not None
    model.train(training)
    true_indices, predicted_indices = [], []
    total_loss, total_examples = 0.0, 0
    for batch_index, (pre, post, target) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        pre, post, target = pre.to(device), post.to(device), target.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(pre, post)
            loss = criterion(logits, target)
            if training:
                loss.backward()
                optimizer.step()
        total_loss += float(loss.detach().item()) * len(target)
        total_examples += len(target)
        true_indices.extend(target.cpu().tolist())
        predicted_indices.extend(logits.detach().argmax(dim=1).cpu().tolist())
    if total_examples == 0:
        raise ValueError("No examples were processed")
    metrics = classification_metrics(true_indices, predicted_indices)
    return {
        "loss": total_loss / total_examples,
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "n": total_examples,
    }


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("head", "fine_tune"), required=True)
    parser.add_argument("--train", type=Path, default=Path("manifests/xbd_shared_v1/train.jsonl"))
    parser.add_argument("--val", type=Path, default=Path("manifests/xbd_shared_v1/validation.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("results/xbd_shared_v1"))
    parser.add_argument("--init-checkpoint", type=Path, help="Best head checkpoint for fine-tuning")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--lr-head", type=float, default=None)
    parser.add_argument("--lr-backbone", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=345)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-train-batches", type=int, help="Only for a smoke test")
    parser.add_argument("--max-val-batches", type=int, help="Only for a smoke test")
    args = parser.parse_args()
    if args.stage == "fine_tune" and args.init_checkpoint is None:
        parser.error("--fine_tune needs --init-checkpoint")
    if args.epochs is None:
        args.epochs = 10 if args.stage == "head" else 8
    if args.lr_head is None:
        args.lr_head = 1e-3 if args.stage == "head" else 1e-4
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        parser.error("epochs, batch size, and patience must be positive")
    canonical = canonical_training_config(args.train, args.val, args.train.parent)
    args.output.mkdir(parents=True, exist_ok=True)
    best_path = args.output / f"{args.stage}_best.pt"
    history_path = args.output / f"{args.stage}_history.json"
    if best_path.exists() or history_path.exists():
        parser.error(f"Outputs already exist in {args.output}; use a new output directory")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    train_set = PairedCropDataset(args.train, augment=True)
    val_set = PairedCropDataset(args.val)
    if {row["scene_id"] for row in train_set.rows} & {row["scene_id"] for row in val_set.rows}:
        raise ValueError("Train and validation manifests share a scene")
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, num_workers=0,
        generator=torch.Generator().manual_seed(args.seed),
    )
    val_loader = DataLoader(val_set, batch_size=args.batch_size, num_workers=0)

    model = PairedResNet18(pretrained=args.stage == "head")
    if args.stage == "fine_tune":
        checkpoint = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
        if checkpoint["stage"] != "head":
            raise ValueError("Fine-tuning must start from the best head checkpoint")
        if checkpoint["config"]["train_manifest_sha256"] != file_sha256(args.train):
            raise ValueError("Head checkpoint used a different training manifest")
        if checkpoint["config"]["val_manifest_sha256"] != file_sha256(args.val):
            raise ValueError("Head checkpoint used a different validation manifest")
        if checkpoint["config"]["smoke_test"] and not (args.max_train_batches or args.max_val_batches):
            raise ValueError("Cannot fine-tune a smoke-test checkpoint as a full run")
        model.load_state_dict(checkpoint["state_dict"])
    model.set_stage(args.stage)
    model.to(device)
    if args.stage == "head":
        optimizer = torch.optim.AdamW(model.head.parameters(), lr=args.lr_head, weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.AdamW([
            {"params": model.head.parameters(), "lr": args.lr_head},
            {"params": (p for p in model.backbone.layer4.parameters() if p.requires_grad),
             "lr": args.lr_backbone},
        ], weight_decay=args.weight_decay)
    # Training is class balanced by construction (1,000 per class), so no
    # extra class weights or replacement sampling are applied.
    criterion = nn.CrossEntropyLoss()
    config = {
        "stage": args.stage,
        "manifest_id": canonical["manifest_id"],
        "split_seed": canonical["seed"],
        "architecture": "shared ResNet18 encoder; 512+512 features; 1024-256-4 head",
        "pretrained_weights": "ResNet18_Weights.IMAGENET1K_V1",
        "image_size": 256,
        "normalization": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
        "augmentation": "paired 90-degree rotations and horizontal/vertical flips on train only",
        "class_balance": "1,000 training buildings per class; unweighted cross-entropy",
        "label_order": list(DAMAGE_LABELS),
        "train_manifest_sha256": file_sha256(args.train),
        "val_manifest_sha256": file_sha256(args.val),
        "init_checkpoint": str(args.init_checkpoint) if args.init_checkpoint else None,
        "device": str(device),
        "seed": args.seed,
        "epochs_requested": args.epochs,
        "batch_size": args.batch_size,
        "patience": args.patience,
        "lr_head": args.lr_head,
        "lr_backbone": args.lr_backbone if args.stage == "fine_tune" else None,
        "weight_decay": args.weight_decay,
        "parameter_counts": parameter_counts(model),
        "torch_version": str(torch.__version__),
        "torchvision_version": str(torchvision.__version__),
        "smoke_test": bool(args.max_train_batches or args.max_val_batches),
    }
    print(json.dumps({"training_config": config}, indent=2), flush=True)
    history, best_f1, stale = [], -1.0, 0
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        epoch_started = time.perf_counter()
        train_metrics = run_epoch(
            model, train_loader, device, criterion, optimizer, args.max_train_batches
        )
        val_metrics = run_epoch(
            model, val_loader, device, criterion, None, args.max_val_batches
        )
        record = {
            "epoch": epoch, "train": train_metrics, "val": val_metrics,
            "seconds": time.perf_counter() - epoch_started,
        }
        history.append(record)
        print(json.dumps(record), flush=True)
        if val_metrics["macro_f1"] > best_f1 + 1e-12:
            best_f1, stale = val_metrics["macro_f1"], 0
            checkpoint = {
                "stage": args.stage, "epoch": epoch, "val_macro_f1": best_f1,
                "state_dict": model.state_dict(), "config": config,
            }
            temp_path = best_path.with_suffix(".tmp")
            torch.save(checkpoint, temp_path)
            temp_path.replace(best_path)
        else:
            stale += 1
            if stale >= args.patience:
                print(f"Early stopping after epoch {epoch}", flush=True)
                break
    output = {
        "config": config,
        "best_val_macro_f1": best_f1,
        "best_checkpoint": str(best_path),
        "epochs_completed": len(history),
        "total_seconds": time.perf_counter() - started,
        "history": history,
    }
    history_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {best_path} and {history_path}", flush=True)


if __name__ == "__main__":
    main()
