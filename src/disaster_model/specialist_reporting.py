"""Read saved specialist metrics for a root-level results.py; no model required."""

import json
from pathlib import Path


def specialist_table(artifacts: str | Path = "artifacts/specialist_v1") -> str:
    path = Path(artifacts)
    records = []
    for stage, name in (("head", "Frozen ResNet18 + trained head"),
                        ("fine_tune", "Final ResNet18 block fine-tuned")):
        metrics = json.loads((path / f"{stage}_metrics.json").read_text(encoding="utf-8"))
        records.append((name, metrics))
    if len({record["n"] for _, record in records}) != 1:
        raise ValueError("Specialist stages use different test sizes")
    lines = [
        f"Supervised image-only classifier (shared held-out n={records[0][1]['n']})",
        f"{'Model':35} {'Accuracy':>9} {'Macro-F1':>9} {'Trainable params':>17}",
    ]
    for name, metrics in records:
        lines.append(
            f"{name:35} {metrics['accuracy']:>9.3f} {metrics['macro_f1']:>9.3f} "
            f"{metrics['parameter_counts']['trainable']:>17,}"
        )
    return "\n".join(lines)
