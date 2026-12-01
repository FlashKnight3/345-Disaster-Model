# Canonical shared split: xbd_shared_v1

This is the fixed **seed-345** shared split requested for the final classifier/Qwen comparison. It supersedes the historical seed-346 `specialist_v1` split for that comparison. No active test size has been selected, and canonical test prediction/metric files have not been generated. Both candidate sets are fixed; keep them unchanged when Rayaan sends his training-only runtime benchmark decision.

| File | Buildings | Per class | Role |
| --- | ---: | ---: | --- |
| `train.jsonl` | 4,000 | 1,000 | Training and Qwen runtime benchmark source |
| `validation.jsonl` | 400 | 100 | Checkpoint selection by validation macro-F1 |
| `test.jsonl` | 400 | 100 | Full shared test candidate |
| `test_200_ids.txt` | 200 IDs | 50 | Ordered fixed fallback subset; one ID per LF-terminated line |
| `test_200.jsonl` | 200 | 50 | Convenience manifest containing exactly those IDs, in that order |

`scene_groups.jsonl` covers all 1,823 eligible scenes and 858 related groups. It records `scene_id`, `related_group`, `split`, `geo_bounds`, post `catalog_id`, `pre_catalog_id`, `disaster_type`, `eligible_buildings`, `is_midterm_scene`, and `is_midterm_related_group`. Bounds are west/south/east/north in longitude/latitude degrees. A group is a connected component of overlapping/nearby labeled bounds (margin 0.0002 degrees), across disaster names. Catalog IDs are recorded for cross-checking; tiles from one satellite catalog can cover different places, so catalog equality alone does not force a group. Annotated building bounds approximate tile footprints: these checks do not prove the absence of overlap in unlabeled image areas.

All 12 midterm scenes and every member of their related groups (220 scenes total) are **train-only**. Whole groups were assigned with a seeded 60/20/20 probability draw before building selection. The initial seed-345 validation pool lacked destroyed-class capacity. A deterministic annotation-only repair moved eight whole, non-midterm groups into validation, retaining all donor class quotas. Every move and its tie-breaking policy is recorded in `split_config.json`; the seed was not rerolled. The final scene counts are 1,123 train / 275 validation / 425 test. These are approximate proportions at group level, not exact building or scene ratios.

Sampling uses class-stratified scene round robin with per-scene/per-class caps of 20 for training and 10 for validation/test, plus up to five examples per available disaster/class in validation/test. All settings, source annotation hashes, class counts and disaster counts are in `split_config.json`. The balanced sample's accuracy must not be described as accuracy under the natural xBD class distribution. Small per-disaster groups need explicit denominators.

## Schema and ordering

Each building row has `manifest_id`, `building_id`, `scene_id`, `true_label`, `disaster_type`, `split`, `pre_image`, and `post_image`. Splits are exactly `train`, `validation`, `test`; the fallback retains `test`. Crop paths are relative to the manifest directory. IDs are ordered lexicographically, and `building_id` is the original `scene:uid` value. Label/probability order is **no damage, minor damage, major damage, destroyed**, corresponding to A/B/C/D. Join Qwen/classifier predictions by building ID and verify labels and active membership before comparing.

## Generation and crop access

From the repository root, create a Python environment, activate it, and install:

```bash
python -m pip install -e .
python -m pip install Pillow==13.0.0
```

The exact original generation command, run from the isolated worktree root, was:

```bash
.venv/bin/python scripts/prepare_shared_split.py --xbd-root data/raw/train --seed 345
```

On Windows, use `python` in the activated environment in place of `.venv/bin/python`. Tracked JSONL and ID files use LF line endings via `.gitattributes`, and the generator writes LF explicitly so manifest hashes remain stable across operating systems.

Place the xBD training archive at `data/raw/train/{images,labels}`. On the original machine, the isolated worktree's `data/raw/train` is a read-only-use link to the existing archive; the images themselves were never modified. Crops live at `data/processed/xbd_shared_v1/crops/` in the isolated worktree, approximately 951 MB. They are ignored by Git. To restore ignored crops from a fresh clone **without changing any manifest IDs**, run:

```bash
python scripts/prepare_shared_split.py --xbd-root data/raw/train --crops-only
python scripts/prepare_shared_split.py --verify-only
python scripts/check_shared_manifest.py
```

`--crops-only` checks the archive's annotation hashes, restores missing/mismatched crop pairs, and verifies the full inventory. It uses the existing `xbd.write_candidate_crops`: matching pre/post building UIDs, RGB 256x256, 24-pixel padding, minimum target side 24, yellow target bounding rectangle width 3, no resampling or center crop. `crop_hashes.jsonl` records both PNG-file SHA-256 and raw RGB-pixel SHA-256 for every crop. Pillow 13.0.0 is pinned for exact PNG regeneration; other encoders can compress identical pixels differently. Source imagery differences are detected when generated crop hashes fail.

The generator refuses to replace existing canonical manifests. To independently rebuild them without changing their committed location, use an empty sibling-depth output directory:

```bash
python scripts/prepare_shared_split.py --xbd-root data/raw/train --seed 345 --manifest-dir tmp/xbd_shared_v1
```

This uses the same crop directory and preserves relative paths because `tmp/xbd_shared_v1` and `manifests/xbd_shared_v1` have equal depth. Compare rebuilt JSONL/ID-file hashes with the `manifest_file_sha256` inventory. The tests also recompute all scene assignments and selected IDs from the archive.

## ID checksums and checker

Hash the lexicographically sorted IDs as UTF-8, one ID per line, **including a final LF**. Compute SHA-256 over those bytes. This differs from the historical specialist checksum, which omitted the final LF.

```text
Verified 4800 buildings across 1594 scenes.
Sorted ID SHA-256 (UTF-8, each ID terminated by LF)
400-building test  87cce165e4c7e5672a1dc1237c4c92aae1b7d341bffa26c6620db2308c4442c7
200-building test  343c8ab7e8e70a8e728e33fc2e82e70086449ec8e010c8214b1868a3b91b748a
```

Both printed values match `split_config.json`. The checker was cherry-picked from Rayaan's commit `9be471202606a019f969238039bb870c5ddc5213`. The package install command is `python -m pip install -e .` from repo root; `-e ..` would target the parent folder.

Our additional audit verifies all 1,413 detected geographic relationships, group consistency, all 220 midterm-related scenes, fallback membership/order/balance, manifest integrity, 256x256 RGB dimensions and every crop's PNG/pixel hashes. `verification.json` and `checker_output.txt` save these checks; `checkpoint_compatibility.json` records old/new exposure.

## Old run and fresh checkpoints

The old seed-346 models are incompatible: 177 canonical test buildings were in their training sample, 14 in their validation sample, and 280 canonical test buildings belong to an old training-related group. Retraining is required. Old `artifacts/specialist_v1` outputs remain historical/exploratory; never relabel them as canonical results. There are also 33 exact canonical test buildings from the already-evaluated old test (86 in old test-related groups). This prior evaluation exposure is disclosed; the canonical design/architecture/hyperparameters were fixed before new training and do not change based on those scores. Do not claim these images have never been evaluated in any earlier run.

Fresh checkpoints are trained only on canonical training/validation manifests, stored separately under `results/xbd_shared_v1/`, and include manifest identifiers and hashes. Batch-normalization affine parameters and running statistics stay frozen in both stages. Both stages use validation macro-F1 only. No canonical test metrics are available yet.

## Active test decision: wait for Rayaan

Rayaan benchmarks Qwen using training examples and confirms 400 or 200 before any canonical test inference. The agreed default is 400 if all five prompt conditions, with a 25% runtime allowance, fit the four-hour inference budget; otherwise use the fixed 200 subset. If 200 also exceeds the budget, resolve runtime before evaluation. Record his report reference **after he confirms the size**:

```bash
python scripts/select_shared_test.py --size 400 --benchmark-reference PATH_OR_LINK_TO_RAYAANS_TRAINING_TIMING_REPORT
```

Use `--size 200` if that is his runtime decision. This creates `evaluation_selection.json` exclusively, without modifying either candidate set or their checksums. Both projects must share this same record. `split_config.json` retains `active_test_size: null` to describe the originally unselected candidates; the selection record becomes authoritative. Do not run this command with a guessed benchmark reference.

The classifier evaluator refuses to run before that record exists, refuses the inactive candidate, and rejects checkpoint provenance from another training/validation split. After selection, use `test.jsonl` for 400 or `test_200.jsonl` for 200. No extra inference is needed for the inactive candidate.
