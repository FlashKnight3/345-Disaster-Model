"""Record Rayaan's runtime-only size decision; does not run test inference."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, choices=(200, 400), required=True)
    parser.add_argument("--benchmark-reference", required=True,
                        help="Reference to Rayaan's training-only Qwen timing report; never test metrics")
    parser.add_argument("--manifest-dir", type=Path, default=Path("manifests/xbd_shared_v1"))
    args = parser.parse_args()
    path = args.manifest_dir / "evaluation_selection.json"
    config = json.loads((args.manifest_dir / "split_config.json").read_text())
    selection = {"manifest_id": config["manifest_id"], "active_test_size": args.size,
                 "decision_basis": "training_only_runtime", "benchmark_reference": args.benchmark_reference,
                 "active_test_ids_sha256": config["test_building_ids_sha256" if args.size == 400 else "test_200_building_ids_sha256"]}
    # Exclusive creation makes an accidental later switch fail visibly.
    with path.open("x", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(selection, indent=2) + "\n")
    print(json.dumps(selection, indent=2))


if __name__ == "__main__":
    main()
