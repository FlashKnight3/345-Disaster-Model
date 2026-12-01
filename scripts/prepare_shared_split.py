"""Generate or verify the fixed seed-345 shared split without model inference."""

import argparse
import json
from pathlib import Path

from disaster_model.shared_split import generate, verify, regenerate_crops


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xbd-root", type=Path, default=Path("data/raw/train"))
    parser.add_argument("--manifest-dir", type=Path, default=Path("manifests/xbd_shared_v1"))
    parser.add_argument("--crop-dir", type=Path, default=Path("data/processed/xbd_shared_v1/crops"))
    parser.add_argument("--pilot-scenes", type=Path, default=Path("manifests/midterm_scene_ids.txt"))
    parser.add_argument("--legacy-dir", type=Path, default=Path("manifests/specialist_v1"))
    parser.add_argument("--seed", type=int, default=345)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--crops-only", action="store_true", help="Restore crops using committed IDs without changing manifests")
    args = parser.parse_args()
    if sum((args.verify_only, args.crops_only, args.plan_only)) > 1:
        parser.error("Choose only one of verify-only, crops-only or plan-only")
    if args.crops_only:
        result = regenerate_crops(args.xbd_root, args.manifest_dir)
    elif args.verify_only:
        result = verify(args.manifest_dir)
    else:
        result = generate(args.xbd_root, args.manifest_dir, args.crop_dir, args.pilot_scenes,
                          args.legacy_dir, args.seed, args.plan_only)
        if not args.plan_only:
            result = verify(args.manifest_dir)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
