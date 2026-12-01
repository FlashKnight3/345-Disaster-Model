"""Read saved specialist metrics for a root-level results.py; no model required."""

import json
from pathlib import Path


def specialist_table(artifacts: str | Path = "artifacts/xbd_shared_v1") -> str:
    path = Path(artifacts)
    if path.name == "xbd_shared_v1" and any(not (path / f"{stage}_metrics.json").is_file() for stage in ("head", "fine_tune")):
        return "Canonical specialist test results pending Rayaan's active-size decision and final evaluation."
    records = []
    for stage, name in (("head", "Frozen ResNet18 + trained head"),
                        ("fine_tune", "Final ResNet18 block fine-tuned")):
        metrics = json.loads((path / f"{stage}_metrics.json").read_text(encoding="utf-8"))
        records.append((name, metrics))
    if len({record["n"] for _, record in records}) != 1:
        raise ValueError("Specialist stages use different test sizes")
    identifiers = {record.get("manifest_id") for _, record in records}
    if len(identifiers) != 1:
        raise ValueError("Specialist stages use different manifests")
    canonical = identifiers == {"xbd_shared_v1"}
    if canonical and len({record["test_building_ids_sha256"] for _, record in records}) != 1:
        raise ValueError("Specialist stages use different test building IDs")
    status = "canonical xbd_shared_v1" if canonical else "historical seed-346 exploratory run"
    lines = [
        f"Supervised image-only classifier ({status}; n={records[0][1]['n']})",
        f"{'Model':35} {'Accuracy':>9} {'Macro-F1':>9} {'Trainable params':>17}",
    ]
    for name, metrics in records:
        lines.append(
            f"{name:35} {metrics['accuracy']:>9.3f} {metrics['macro_f1']:>9.3f} "
            f"{metrics['parameter_counts']['trainable']:>17,}"
        )
    return "\n".join(lines)
