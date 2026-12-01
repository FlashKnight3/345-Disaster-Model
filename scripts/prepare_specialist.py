"""Create scene-separated, class-balanced manifests and marked xBD crops."""

import argparse
import json
from pathlib import Path

from disaster_model.specialist_data import plan_split, summarize_plan, write_split_artifacts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xbd-root", type=Path, default=Path("data/raw/train"))
    parser.add_argument("--manifest-dir", type=Path, default=Path("manifests/specialist_v1"))
    parser.add_argument("--crop-dir", type=Path, default=Path("data/processed/specialist_v1/crops"))
    parser.add_argument("--seed", type=int, default=346)
    parser.add_argument("--pilot-scenes", type=Path, default=Path("manifests/midterm_scene_ids.txt"))
    parser.add_argument("--train-per-class", type=int, default=1000)
    parser.add_argument("--val-per-class", type=int, default=100)
    parser.add_argument("--test-per-class", type=int, default=100)
    parser.add_argument("--plan-only", action="store_true", help="Check quotas without writing crops")
    args = parser.parse_args()
    pilot_scenes = frozenset(
        line.strip() for line in args.pilot_scenes.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    )
    scenes, groups, assignment, chosen = plan_split(
        args.xbd_root, args.seed, args.train_per_class, args.val_per_class,
        args.test_per_class, pilot_scenes,
    )
    if args.plan_only:
        summary = summarize_plan(scenes, groups, assignment, chosen)
    else:
        summary = write_split_artifacts(
            scenes, groups, assignment, chosen, args.manifest_dir,
            args.crop_dir, args.seed, pilot_scenes,
        )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
