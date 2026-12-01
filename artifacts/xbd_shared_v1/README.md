# Canonical seed-345 training artifacts

These are fresh xbd_shared_v1 training/validation outputs, not test results.
Both full checkpoints are stored separately under ignored `results/xbd_shared_v1/`.
`training_summary.json` records exact manifest/checkpoint hashes and model-state checks.

| Stage | Selected epoch | Validation macro-F1 | Training seconds |
| --- | ---: | ---: | ---: |
| Frozen backbone + head | 6 | 0.604131 | 251.7 |
| Final block fine-tuned | 5 | 0.649893 | 255.5 |

The two histories contain every epoch; `training_curves.png` uses training and
validation only. `training_example_inference.json` is a smoke check on one TRAINING
building, not a test measurement. `environment.txt` records the isolated environment.

Checkpoint audit confirmed that the head-stage backbone is identical to ImageNet,
fine-tuning leaves all backbone weights outside layer4 unchanged, and every BN
running statistic and affine parameter remains exactly equal to its pretrained value.

No canonical test predictions, metrics, confusion matrices or selected test examples
have been generated. Rayaan must first send the runtime-only active-size decision;
see [the handoff](../../docs/rayaan-handoff.md). Old `artifacts/specialist_v1` scores
are historical/exploratory and must not substitute for pending canonical results.
