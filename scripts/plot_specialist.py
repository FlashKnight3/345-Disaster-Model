"""Make report figures and an example sheet from saved specialist results."""

import argparse
import csv
import json
import os
from pathlib import Path
import shutil

from PIL import Image, ImageDraw

# Keep font caches in the project rather than a protected home dir.
os.environ.setdefault("XDG_CACHE_HOME", str(Path("data/cache").resolve()))
os.environ.setdefault("MPLCONFIGDIR", str(Path("data/cache/matplotlib").resolve()))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from disaster_model.conditions import DAMAGE_LABELS


SHORT_LABELS = ("None", "Minor", "Major", "Destroyed")


def training_curves(artifacts: Path, histories: Path) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for row_index, (stage, name) in enumerate((("head", "Frozen backbone"), ("fine_tune", "Final block fine-tuned"))):
        history = json.loads((histories / f"{stage}_history.json").read_text())
        records = history["history"]
        epochs = [record["epoch"] for record in records]
        best_epoch = max(records, key=lambda record: record["val"]["macro_f1"])["epoch"]
        for column_index, (key, title) in enumerate((("loss", "Cross-entropy loss"), ("macro_f1", "Macro-F1"))):
            ax = axes[row_index, column_index]
            ax.plot(epochs, [record["train"][key] for record in records], "o-", label="Train")
            ax.plot(epochs, [record["val"][key] for record in records], "o-", label="Validation")
            ax.axvline(best_epoch, color="gray", linestyle=":", label="Selected checkpoint")
            ax.set(title=f"{name}: {title}", xlabel="Epoch", ylabel=title)
            ax.set_xticks(epochs)
            ax.grid(alpha=0.2)
            if column_index == 0:
                ax.legend(fontsize=8)
    figure.savefig(artifacts / "training_curves.png", dpi=180)
    plt.close(figure)


def confusion_figure(artifacts: Path, stage: str, metrics: dict) -> None:
    matrix = metrics["confusion_matrix"]
    figure, ax = plt.subplots(figsize=(5.5, 4.8), constrained_layout=True)
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(max(row) for row in matrix))
    ax.set(
        title=f"{'Frozen backbone' if stage == 'head' else 'Fine-tuned final block'}: test confusion matrix",
        xlabel="Predicted damage", ylabel="xBD damage",
    )
    ax.set_xticks(range(4), SHORT_LABELS, rotation=30, ha="right")
    ax.set_yticks(range(4), SHORT_LABELS)
    for i in range(4):
        for j in range(4):
            value = matrix[i][j]
            ax.text(j, i, str(value), ha="center", va="center",
                    color="white" if value > 0.55 * image.get_clim()[1] else "black")
    figure.colorbar(image, ax=ax, label="Buildings")
    figure.savefig(artifacts / f"{stage}_confusion.png", dpi=180)
    plt.close(figure)


def comparison_table(artifacts: Path, histories: Path, metrics_by_stage: dict) -> None:
    rows = []
    for stage, name in (("head", "Frozen ResNet18 + trained head"),
                        ("fine_tune", "Final ResNet18 block fine-tuned")):
        metrics = metrics_by_stage[stage]
        history = json.loads((histories / f"{stage}_history.json").read_text())
        rows.append({
            "model": name,
            "test_n": metrics["n"],
            "validation_macro_f1": round(history["best_val_macro_f1"], 4),
            "test_accuracy": round(metrics["accuracy"], 4),
            "test_macro_f1": round(metrics["macro_f1"], 4),
            "total_parameters": metrics["parameter_counts"]["total"],
            "trainable_parameters": metrics["parameter_counts"]["trainable"],
            "checkpoint_epoch": metrics["checkpoint_epoch"],
        })
    with (artifacts / "comparison_table.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def example_sheet(artifacts: Path, manifest: Path) -> None:
    with (artifacts / "fine_tune_predictions.csv").open(newline="", encoding="utf-8") as file:
        predictions = list(csv.DictReader(file))
    image_rows = {row["building_id"]: row for row in (
        json.loads(line) for line in manifest.read_text().splitlines()
    )}
    examples = []
    for label in DAMAGE_LABELS:
        in_class = sorted((row for row in predictions if row["true_label"] == label),
                          key=lambda row: row["building_id"])
        correct = next(row for row in in_class if row["predicted_label"] == label)
        wrong = next(row for row in in_class if row["predicted_label"] != label)
        examples.extend((correct, wrong))
    width, tile, caption = 1024, 256, 60
    sheet = Image.new("RGB", (width, 4 * (tile + caption)), "white")
    draw = ImageDraw.Draw(sheet)
    selected = []
    for index, row in enumerate(examples):
        source = image_rows[row["building_id"]]
        x, y = (index % 2) * 512, (index // 2) * (tile + caption)
        for image_index, key in enumerate(("pre_image", "post_image")):
            with Image.open(manifest.parent / source[key]) as image:
                sheet.paste(image.convert("RGB"), (x + image_index * tile, y))
        correct = row["true_label"] == row["predicted_label"]
        draw.text((x + 4, y + tile + 4),
                  f"{'Correct' if correct else 'Error'} | xBD: {row['true_label']} | model: {row['predicted_label']}",
                  fill="black")
        draw.text((x + 4, y + tile + 25), row["building_id"][:63], fill="black")
        draw.text((x + 4, y + tile + 43), "Before                              After", fill="black")
        selected.append({
            "building_id": row["building_id"], "true_label": row["true_label"],
            "predicted_label": row["predicted_label"], "correct": correct,
            "confidence": row["confidence"],
        })
    sheet.save(artifacts / "selected_examples.jpg", quality=90)
    with (artifacts / "selected_examples.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(selected[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(selected)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/xbd_shared_v1"))
    parser.add_argument("--histories", type=Path, default=Path("results/xbd_shared_v1"))
    parser.add_argument("--test", type=Path, default=Path("manifests/xbd_shared_v1/test.jsonl"))
    parser.add_argument("--training-only", action="store_true", help="Plot only train/validation curves without reading test metrics or images")
    args = parser.parse_args()
    args.artifacts.mkdir(parents=True, exist_ok=True)
    if args.training_only:
        training_curves(args.artifacts, args.histories)
        print(f"Saved training/validation curves to {args.artifacts}")
        return
    metrics = {
        stage: json.loads((args.artifacts / f"{stage}_metrics.json").read_text())
        for stage in ("head", "fine_tune")
    }
    if args.histories.resolve() != args.artifacts.resolve():
        for stage in ("head", "fine_tune"):
            shutil.copyfile(
                args.histories / f"{stage}_history.json",
                args.artifacts / f"{stage}_history.json",
            )
    training_curves(args.artifacts, args.histories)
    for stage, stage_metrics in metrics.items():
        confusion_figure(args.artifacts, stage, stage_metrics)
    comparison_table(args.artifacts, args.histories, metrics)
    example_sheet(args.artifacts, args.test)
    print(f"Saved training curves, confusion matrices, comparison table, and examples to {args.artifacts}")


if __name__ == "__main__":
    main()
