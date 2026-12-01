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

## Runtime decision still pending

Please benchmark Qwen using TRAINING examples and send the active size and
timing-report reference. Both candidates are fixed; neither project should
run canonical test inference until that decision is shared and recorded.
The current protocol uses 400 if all five conditions plus 25% runtime allowance
fit four hours; otherwise use the predetermined 200. Resolve runtime first if
200 also does not fit. Do not choose based on metrics or inspect test outputs
to make the size decision.

After your confirmation, create and share `evaluation_selection.json` using
`scripts/select_shared_test.py`. Only evaluate that candidate. The classifier
will refuse test evaluation before selection or with a mismatched checkpoint.

## Classifier correction and prediction contract

The old classifier session already evaluated seed-346 checkpoints. They have
training/model-selection overlap with the canonical test and cannot supply
the final comparison. They remain explicitly historical/exploratory. Fresh
models are trained on canonical train/validation with the same fixed settings,
selecting by validation macro-F1. Do not use `artifacts/specialist_v1` as final
shared results. Prior exposure also includes 33 exact canonical test buildings
in the old evaluated test; this is disclosed, so do not claim every image is
new to all previous runs. No canonical test metrics have been generated.

After active-size selection, the paired evaluator writes
`artifacts/xbd_shared_v1/{head,fine_tune}_predictions.csv` and corresponding
metrics. Each CSV row includes `manifest_id`, `model_id`, `checkpoint_sha256`,
`building_id`, `scene_id`, `disaster_type`, `split`, `true_label`,
`predicted_choice`, `predicted_label`, `confidence`, `p_no_damage`,
`p_minor_damage`, `p_major_damage`, `p_destroyed`. Join by exact building ID,
check the ordered active-ID checksum and true labels, and compare against
Qwen image-only as the primary image-only baseline. Keep all Qwen text
conditions paired on those same IDs.

For root `results.py`, canonical TEST results are pending; do not silently
fall back to old metrics. Read compact saved canonical metrics once they
exist, without loading models or xBD imagery. Report macro-F1, accuracy,
per-class precision/recall/F1/support, confusion matrices and per-disaster
counts/metrics. State that class balance is artificial. The reporting
helper defaults to pending canonical results; explicitly requested seed-346
output is labeled exploratory.
