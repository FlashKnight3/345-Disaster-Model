# Supervised paired-image specialist: final runbook

This classifier is a learned, image-only baseline for the Qwen text-versus-image
experiment. It uses the same 256 x 256 before/after marked building crops as
Qwen. The midterm 12-building run remains separate and unchanged.

## Architecture and data

One ImageNet-pretrained ResNet18 encoder processes the pre-disaster and
post-disaster crop with **shared weights**. Its 1,000-class layer is replaced by
identity, producing two 512-dimensional feature vectors. Their concatenation
passes through `Linear(1024,256) -> ReLU -> Dropout(0.3) -> Linear(256,4)`.
The four outputs are logits in this exact order: no damage, minor damage, major
damage, destroyed. The network has 11,439,940 parameters total. The head-only
stage trains 263,428; the final-block stage trains 8,652,036. Batch-normalization
running statistics and affine parameters stay frozen in both stages.

The split is described in [the shared manifest README](../manifests/specialist_v1/README.md).
There are 4,000 class-balanced training buildings, 400 validation buildings,
and 400 held-out test buildings. The first 12 pilot scenes and geographically
linked scenes are in the training pool, never validation or test. All split
assignments occur at scene-group level. The `test_200.jsonl` fallback is a
predeclared subset of the 400 test buildings. The split seed is 346. The
training set's class balance makes unweighted cross-entropy appropriate.

The original 256-pixel crops are normalized using ImageNet mean
`[0.485, 0.456, 0.406]` and standard deviation `[0.229, 0.224, 0.225]`.
Training applies the same random 90-degree rotation and horizontal/vertical
flips to each before/after pair. Validation and test use no augmentation.
There is no 224-pixel center crop, so the model receives the full view that
Qwen receives. The yellow box marks the target and is not a damage label.

## Reproduce locally

Use Python 3.10 or newer. The local Mac run used Python 3.10.5, PyTorch 2.14.1,
torchvision 0.29.1, and MPS on an Apple M3 Pro with 36 GB unified memory.
ResNet18 ImageNet weights are downloaded on the first head-training run; the
official file is approximately 45 MB and its SHA-256 in this run was
`f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`.
The xBD training archive must be placed at `data/raw/train/{images,labels}`.
The source imagery is not in Git.

```bash
python -m pip install -e '.[analysis]'
python scripts/prepare_specialist.py --plan-only
python scripts/prepare_specialist.py
python scripts/train_specialist.py --stage head --output results/specialist_v1 --epochs 10 --batch-size 32
python scripts/train_specialist.py --stage fine_tune --init-checkpoint results/specialist_v1/head_best.pt --output results/specialist_v1 --epochs 8 --batch-size 32
python scripts/evaluate_specialist.py --test manifests/specialist_v1/test.jsonl --output results/specialist_recheck
python scripts/subset_specialist_results.py
python scripts/plot_specialist.py
```

The scripts choose CUDA, then MPS, then CPU automatically. The `results/`
checkpoint directory and `data/` crops are ignored by Git. To rerun evaluation
without retraining, supply local checkpoint paths with `--head-checkpoint` and
`--fine-checkpoint`. The evaluator refuses to overwrite existing results, so
the example saves the repeat run under ignored `results/specialist_recheck/`.
The subsequent subset and plot commands use the committed primary results in
`artifacts/specialist_v1/`. All saved numerical files there are compact and
intended for Git.

**Live inference demonstration** (one fixed test example, no training):

```bash
python scripts/predict_specialist.py --checkpoint results/specialist_v1/fine_tune_best.pt --manifest manifests/specialist_v1/test.jsonl --index 0
```

The one-image-pair command needs the local checkpoint and prepared crop files.
It displays the xBD label only for comparison after inference. In this run,
head training took 306.5 seconds and final-block fine-tuning took 275.1 seconds
on MPS. These times exclude data preparation and first-time weight download.

## Actual held-out results

| Model | Selected validation macro-F1 | Test accuracy | Test macro-F1 |
| --- | ---: | ---: | ---: |
| Frozen backbone, trained head | 0.5716 | 0.5875 (235/400) | 0.5795 |
| Final block fine-tuned | 0.6082 | 0.6350 (254/400) | 0.6307 |

The test contains 100 buildings per class. On the 200-building predeclared
fallback, the head-only model achieved accuracy 0.575 and macro-F1 0.566; the
fine-tuned model achieved accuracy 0.635 and macro-F1 0.629. The official
numbers, exact checkpoint hashes, per-class scores, and confusion matrices
are in `artifacts/specialist_v1/`. Report the 400-building results as primary;
compare to Qwen only on identical building IDs. The four-class softmax
confidence is not a calibrated probability of being correct.

## Files and limitations

- `{head,fine_tune}_predictions.csv`: one row per test building, keyed by
  `building_id` and `scene_id`; includes `disaster_type`, `true_label`,
  `predicted_label`, `confidence`, and probabilities `p_no_damage`,
  `p_minor_damage`, `p_major_damage`, `p_destroyed`.
- `{head,fine_tune}_metrics.json`: n, accuracy, macro-F1, per-class
  precision/recall/F1/support, confusion matrix, disaster-type breakdown,
  parameter counts, checkpoint epoch/hash, device, and evaluation time.
- `comparison.json` and `comparison_table.csv`: concise two-model summary.
- `{head,fine_tune}_history.json`: every epoch's training and validation loss,
  accuracy, macro-F1, configuration, and runtime.
- `*_200.*`: exact fallback-subset results; no second model inference.
- `training_curves.png`, `*_confusion.png`, `selected_examples.jpg`, and
  `selected_examples.csv`: report-ready figures and deterministic illustrative
  examples (one correct and one error from each class).

Many buildings are small or partly obscured, and the dataset's labels and
disaster types are unevenly distributed. A balanced 400-building test supports
class comparison but does not estimate accuracy under the naturally imbalanced
xBD distribution. Per-disaster results with small denominators are descriptive.
The geographic grouping uses labeled polygon extents, so it reduces but cannot
prove the absence of every possible unlabeled tile overlap. Training seeds are
fixed, but exact bitwise replication across hardware is not guaranteed.
