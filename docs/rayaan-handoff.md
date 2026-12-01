# Handoff for the shared Qwen run and root `results.py`

The specialist training and one-time test evaluation are complete on branch
`prad/tasks`. The 12-building midterm files were not changed.

## Shared test set

- **Primary:** `manifests/specialist_v1/test.jsonl`, 400 buildings / 100 per
  damage class. Ordered building-ID SHA-256 (in `split_config.json`):
  `afb95843d76a8bbbaea2e29ab799d63006e65bb9b219f85c58fa656ec7b67a2e`.
- **Predeclared fallback:** `manifests/specialist_v1/test_200.jsonl`, exactly
  50 per class and a subset of the primary test.
- Rows include the Qwen-compatible `building_id`, `pre_image`, `post_image`,
  `true_label`, `disaster_type`, and `split`, plus `scene_id`. Paths resolve
  relative to the manifest. The local generated crops are under ignored
  `data/processed/specialist_v1/crops/`.
- The test buildings and related geographic scene groups are disjoint from
  specialist training and validation. All 12 midterm pilot scenes were placed
  in the training pool, not the final test.

Use one of these exact manifests for every final Qwen condition. If Qwen only
finishes 200, use the **same** 200 IDs in any model comparison; do not compare
Qwen's 200 with the specialist's 400. The old 12-building midterm numbers are
separate pilot observations.

## Saved specialist results

`artifacts/specialist_v1/` is intended for Git. Key files:

| File | Use |
| --- | --- |
| `head_metrics.json`, `fine_tune_metrics.json` | Exact 400-building numerical results |
| `head_predictions.csv`, `fine_tune_predictions.csv` | One row per shared building; join on `building_id` |
| `head_metrics_200.json`, `fine_tune_metrics_200.json` | Exact 200-building fallback metrics |
| `head_predictions_200.csv`, `fine_tune_predictions_200.csv` | Fallback join files |
| `comparison_table.csv`, `training_curves.png`, `*_confusion.png` | Report and slides |

The primary 400-building results are:

| Model | Accuracy | Macro-F1 |
| --- | ---: | ---: |
| Frozen ResNet18 backbone + trained head | 0.5875 (235/400) | 0.5795 |
| Final ResNet18 block partially fine-tuned | 0.6350 (254/400) | 0.6307 |

The per-class confusion matrices and checkpoint hashes are in the metric JSON.
The specialist's `confidence`/`p_*` fields are four-class softmax values, not
calibrated probabilities of correctness.

## Root `results.py` integration

The required `python results.py` must print saved numerical results **without**
loading Qwen, loading ResNet18, or needing xBD imagery. Rayaan owns the main
root-level script. The specialist portion can read the two metric JSON files
directly with Python's standard library, or use
`disaster_model.specialist_reporting.specialist_table()` after installing the
package. The helper already prints:

```text
Supervised image-only classifier (shared held-out n=400)
Model                                Accuracy  Macro-F1  Trainable params
Frozen ResNet18 + trained head          0.588     0.579           263,428
Final ResNet18 block fine-tuned         0.635     0.631         8,652,036
```

Before printing a direct Qwen-versus-specialist comparison, verify identical
`building_id` sets and labels on both sides and state whether the denominator
is 400 or the 200 fallback. The specialist output schema is documented in
`artifacts/specialist_v1/README.md`. The full methods and rerun commands are
in `docs/specialist-runbook.md`.
