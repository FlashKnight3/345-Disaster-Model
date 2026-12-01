# Rayaan handoff: canonical xbd_shared_v1

Use `manifests/xbd_shared_v1/` (seed 345), not the earlier seed-346
`specialist_v1` directory. The [canonical README](../manifests/xbd_shared_v1/README.md)
contains the exact checker output, both checksums, schemas, source/crop access
and regeneration commands, scene grouping limitations, and overlap audit.

## Files ready for the Qwen runner

- `train.jsonl`: 4,000 balanced buildings; source for runtime benchmarking.
- `validation.jsonl`: 400 balanced buildings; classifier checkpoint selection.
- `test.jsonl`: fixed 400-building candidate, 100 per damage class.
- `test_200_ids.txt`: sorted fixed fallback IDs, one per LF-terminated line.
- `test_200.jsonl`: the same fallback as a ready-to-read manifest, 50 per class.
- `scene_groups.jsonl`: all eligible scene/group assignments and midterm flags.
- `split_config.json`: seed, settings, class/disaster counts, checksums, source
  annotation hashes, generation command and initially pending test selection.
- `crop_hashes.jsonl`: exact PNG and RGB-pixel checksums for both crops per ID.
- `checkpoint_compatibility.json`, `verification.json`, `checker_output.txt`:
  overlap findings and independent verification results.

Rows have `manifest_id`, `building_id`, `scene_id`, `true_label`, `disaster_type`,
`split`, `pre_image`, `post_image`. Crop paths are relative to the manifest.
Split names match your checker: train / validation / test. Label order is
no damage / minor damage / major damage / destroyed (A/B/C/D).

Your checker commit 9be4712 has been cherry-picked and passes. Both sorted-ID
SHA-256 values match split_config.json using UTF-8 and a final LF after every
ID. All 12 midterm scenes and their full related groups (220 scenes) are
train-only. Our additional verification checks all detected geographic pairs
and every generated crop hash; annotated bounds do not prove full-footprint
imagery non-overlap.

## Selected shared test

Your commit `5600400` selected the full 400-building `test.jsonl` based on the
training-only benchmark at `results/qwen-t4-benchmark/run.json`. We cherry-picked
it as `07c1a00`. The selection record's ordered test-ID SHA-256 is
`87cce165e4c7e5672a1dc1237c4c92aae1b7d341bffa26c6620db2308c4442c7`.
Use those same 400 building IDs for every final Qwen condition and for direct
classifier comparisons. The 200-building candidate remains an unused fallback.

## Classifier correction and prediction contract

The old classifier session already evaluated seed-346 checkpoints. They have
training/model-selection overlap with the canonical test and cannot supply
the final comparison. They remain explicitly historical/exploratory. Fresh
models are trained on canonical train/validation with the same fixed settings,
selecting by validation macro-F1. Do not use `artifacts/specialist_v1` as final
shared results. Prior exposure also includes 33 exact canonical test buildings
in the old evaluated test; this is disclosed, so do not claim every image is
new to all previous runs.

The paired evaluator has written
`artifacts/xbd_shared_v1/{head,fine_tune}_predictions.csv` and corresponding
metrics. Each CSV row includes `manifest_id`, `model_id`, `checkpoint_sha256`,
`building_id`, `scene_id`, `disaster_type`, `split`, `true_label`,
`predicted_choice`, `predicted_label`, `confidence`, `p_no_damage`,
`p_minor_damage`, `p_major_damage`, `p_destroyed`. Join by exact building ID,
check the ordered active-ID checksum and true labels, and compare against
Qwen image-only as the primary image-only baseline. Keep all Qwen text
conditions paired on those same IDs.

| Classifier | Test accuracy | Test macro-F1 |
| --- | ---: | ---: |
| Frozen backbone + trained head | 0.5025 (201/400) | 0.4960 |
| Final block fine-tuned | 0.5325 (213/400) | 0.5261 |

## Completed Qwen results and combined reporting

The completed Qwen run is committed as
`artifacts/xbd_shared_v1/qwen_predictions.jsonl.gz` with its metadata in
`qwen_run.json`. It uses the same selected 400 buildings as both classifiers.
The final runner uses indirect structural evidence, neutral text, text-only
controls, and mismatched-image controls in addition to image-only and
matching/conflicting evidence. These produce 14 prompt records per building
(5,600 total). The explicit class-name claims in the midterm demo remain a
separate experiment.

From the repository root, run:

```bash
python results.py
```

This recomputes core numerical results from committed predictions without
loading models or xBD imagery. It validates the selected building IDs, labels,
run metadata, condition counts, and paired control prompts, then prints
accuracy, macro-F1, per-class metrics, confusion matrices, disaster counts,
claim-following and eligible-flip rates, and subgroup results. Accuracy
describes the balanced sample. The classifier reporting helper defaults to
canonical results; explicitly requested seed-346 output is labeled exploratory.
