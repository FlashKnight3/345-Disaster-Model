> Historical seed-346 exploratory run. Superseded for the final shared comparison by `manifests/xbd_shared_v1/`. These results/checkpoints must not be presented as canonical seed-345 results.

# Specialist result files for the final project

These are **actual saved outputs** from the frozen-head and partially
fine-tuned ResNet18 classifiers. They are compact enough to commit. The model
checkpoints and xBD crops remain local under ignored `results/` and `data/`.

- `comparison.json` summarizes the two models on the 400-building shared test.
- `head_metrics.json` and `fine_tune_metrics.json` contain exact accuracy,
  macro-F1, four-class precision/recall/F1, confusion matrices, per-disaster
  results, parameter counts, and checkpoint SHA-256 values.
- `head_predictions.csv` and `fine_tune_predictions.csv` contain one row per
  building, keyed by `building_id` and `scene_id`. Both have the **same 400 IDs**.
  `true_label` is the xBD label. `predicted_label` is the model's top class.
  The four `p_*` columns are softmax values in order no damage, minor damage,
  major damage, destroyed. `confidence` is the largest of those four values;
  it is not calibrated correctness probability.
- `*_200.*` files contain the fixed 200-building fallback subset. Use these
  only if Qwen also uses `manifests/specialist_v1/test_200.jsonl`.
- `comparison_table.csv`, `training_curves.png`, `*_confusion.png`, and
  `selected_examples.*` are report and slide materials.
- `{head,fine_tune}_history.json` records every training and validation epoch,
  configuration, software versions, runtime, and selected checkpoint.

For Rayaan's root-level `results.py`, read the two `*_metrics.json` files and
print their `n`, `accuracy`, `macro_f1`, `per_class`, and `confusion_matrix`
fields. The script must use the committed saved files and must not load model
weights or rerun inference. Compare Qwen and specialist results only after
matching `building_id` sets (400 primary, or the same 200 fallback subset).
