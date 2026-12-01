> Historical seed-346 exploratory run. Superseded for the final shared comparison by `manifests/xbd_shared_v1/`. These results/checkpoints must not be presented as canonical seed-345 results.

# Shared final building split (version 1)

These manifests are the common building set for the supervised classifier and
Rayaan's Qwen experiments. **Do not choose examples based on model outputs.**
The 400-row `test.jsonl` is the primary held-out test; `test_200.jsonl` is a
fixed, balanced subset for Qwen if the larger run is too costly. A comparison
must use the same building IDs on both sides.

| Manifest | Buildings | Per damage class | Purpose |
| --- | ---: | ---: | --- |
| `train.jsonl` | 4,000 | 1,000 | Specialist training only |
| `val.jsonl` | 400 | 100 | Specialist model selection only |
| `test.jsonl` | 400 | 100 | Shared final evaluation |
| `test_200.jsonl` | 200 | 50 | Predeclared shared fallback |

Every row contains `building_id`, `scene_id`, `disaster_type`, `pre_image`,
`post_image`, `true_label`, and `split`. Image paths are relative to this
manifest directory and resolve to ignored local crops. The normal project
manifest reader accepts these files; for example, Qwen can run with
`--manifest manifests/specialist_v1/test.jsonl` and a new output directory.
The 200-row fallback has `split: "test"` because it is a subset of the same
held-out split.

`scene_splits.jsonl` records assignments for every eligible scene. Geographic
groups were formed from approximate bounds of labeled building polygons, with
a 0.0002-degree margin; linked scenes were assigned together. This is a
conservative proximity check, not a guarantee that no unlabeled image area
overlaps. All 12 midterm scenes and their linked groups were assigned to the
training pool, so final evaluation does not reuse the pilot. `split_config.json`
records the seed, counts, and SHA-256 of ordered test building IDs.

The manifests were generated from the local xBD training archive with:

```bash
python scripts/prepare_specialist.py
```

The generated crops are intentionally ignored by Git. Anyone reproducing an
inference run must obtain the xBD data and run the preparation command. The
midterm sample, notebook, and results are unchanged.
