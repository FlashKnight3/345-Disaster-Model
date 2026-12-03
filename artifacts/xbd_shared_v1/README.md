# Canonical seed-345 evaluation artifacts

Rayaan selected the full 400-building `xbd_shared_v1/test.jsonl` using a
training-only runtime benchmark; the committed selection record is
`manifests/xbd_shared_v1/evaluation_selection.json`. Both canonical classifier
checkpoints were evaluated once on that selected balanced test. Full checkpoints
remain under ignored `results/xbd_shared_v1/`; the committed metrics identify
their SHA-256 hashes. `training_summary.json` records training manifest hashes
and model-state checks.

| Stage | Selected epoch | Validation macro-F1 | Test accuracy | Test macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| Frozen backbone + head | 6 | 0.604131 | 0.5025 (201/400) | 0.4960 |
| Final block fine-tuned | 5 | 0.649893 | 0.5325 (213/400) | 0.5261 |

`{head,fine_tune}_predictions.csv` has one row per test building, including
building/scene IDs, xBD and predicted labels, A-D choice, checkpoint hash,
confidence and four softmax values. The matching `*_metrics.json` files contain
per-class precision/recall/F1, confusion matrices and disaster-type breakdowns.
`comparison.json` and `comparison_table.csv` summarize both models. Figures
include `training_curves.png`, both `*_confusion.png` matrices, and
`selected_examples.jpg` with its ID list in `selected_examples.csv`.

The histories contain every epoch; training curves use training and validation
only. The example sheet was chosen deterministically from the saved test
predictions for illustration, not model selection. `training_example_inference.json`
is a smoke check on one TRAINING building. `environment.txt` records the setup.

Checkpoint audit confirmed that the head-stage backbone is identical to ImageNet,
fine-tuning leaves all backbone weights outside layer4 unchanged, and every BN
running statistic and affine parameter remains exactly equal to its pretrained value.

The test has 100 buildings per class. Accuracy therefore describes this balanced
sample, not the natural xBD class mix. The softmax values are not calibrated
probabilities of correctness. The prior seed-346 `artifacts/specialist_v1`
scores remain historical/exploratory and must not replace these canonical
results.

`qwen_predictions.jsonl.gz` contains the 5,600 prompt-level Qwen predictions.
`qwen_run.json` records the model revision, hardware, quantization, software
versions, and scoring time. Run `python results.py` from the repository root
to recompute both models' tables and the paired Qwen controls.
