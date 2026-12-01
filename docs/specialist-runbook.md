# Canonical paired-image specialist runbook

The final comparison uses `manifests/xbd_shared_v1`, seed 345. See the
[canonical split README](../manifests/xbd_shared_v1/README.md) for exact IDs,
checksums, source/crop regeneration, grouping checks and prior-run exposure.
`specialist_v1` is a historical seed-346 exploratory run; its checkpoints are
incompatible with the canonical holdout and its test scores are not final results.

## Architecture and fixed training protocol

One shared ImageNet `ResNet18_Weights.IMAGENET1K_V1` encoder processes both
marked 256x256 images. Concatenate pre then post 512-dimensional vectors and
apply `Linear(1024,256) -> ReLU -> Dropout(0.3) -> Linear(256,4)`.
Label order is no damage, minor damage, major damage, destroyed (A/B/C/D).
Convert RGB values to [0,1] and normalize with ImageNet mean
[0.485,0.456,0.406] and std [0.229,0.224,0.225]. Keep all 256 pixels; no
224-pixel center crop. Training uses matching random 90-degree rotations and
horizontal/vertical flips on each pre/post pair. Validation/test use no augmentation.

Train the head for up to 10 epochs (AdamW lr 1e-3, weight decay 1e-4), then
start partial fine-tuning from the best head checkpoint for up to 8 epochs
(head lr 1e-4, layer4 lr 1e-5, weight decay 1e-4). Batch size is 32, training
seed 345, patience 3. Both stages select strictly by validation macro-F1. Save
the head checkpoint independently before unfreezing only layer4 and the head.
Batch-normalization running statistics AND affine parameters stay frozen in
both stages. Balanced training uses unweighted cross-entropy. These settings
were retained from the earlier implementation, without tuning on new test scores.

## Install and restore data

Use a separate environment. The corrected Mac run uses Python 3.14,
Pillow 13.0.0, PyTorch 2.15.0, torchvision 0.29.2 and Apple MPS.
Exact bitwise replication across hardware/library versions is not guaranteed.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m pip install Pillow==13.0.0 torch==2.15.0 torchvision==0.29.2
python scripts/prepare_shared_split.py --xbd-root data/raw/train --crops-only
python scripts/check_shared_manifest.py
```

Place the xBD archive at `data/raw/train/{images,labels}` first. Source imagery,
generated crops, local weight cache and checkpoints are ignored by Git.

## Train and select checkpoints

```bash
python scripts/train_specialist.py --stage head --output results/xbd_shared_v1 --epochs 10 --batch-size 32 --seed 345 --device mps
python scripts/train_specialist.py --stage fine_tune --init-checkpoint results/xbd_shared_v1/head_best.pt --output results/xbd_shared_v1 --epochs 8 --batch-size 32 --seed 345 --device mps
```

`--device auto` chooses CUDA, MPS, then CPU on another machine. Use a new
`--output` directory for an intentional rerun; existing checkpoints/history are
never overwritten. Fine-tuning validates the head's training/validation hashes.
Fresh full checkpoints include `manifest_id`, `split_seed`, training and
validation manifest hashes, epoch and validation macro-F1. They cannot be
substituted with seed-346 or pilot checkpoints.

`artifacts/xbd_shared_v1/` contains the compact canonical training histories,
checkpoint metadata, and selected 400-building test results.

## Selected test evaluation

Rayaan's training-only Qwen runtime benchmark selected the full 400-building
`test.jsonl` in `evaluation_selection.json`. His commit `5600400` was
cherry-picked before either canonical checkpoint was evaluated. Both models
were evaluated once on that selected manifest. To repeat evaluation locally,
use a new ignored output directory so the committed outputs are preserved:

```bash
python scripts/evaluate_specialist.py --test manifests/xbd_shared_v1/test.jsonl --output results/xbd_shared_v1_recheck
```

The evaluator rejects the inactive 200-building set, mismatched
train/validation provenance, wrong stage or smoke checkpoint before any model
inference. Output files include manifest/model/
checkpoint identifiers, exact building IDs and labels, A-D choices, four-class
probabilities, per-class and per-disaster metrics with denominators. The
probabilities are softmax preferences, not calibrated correctness probabilities.
Report balanced-test accuracy as balanced-sample accuracy; do not imply the
natural xBD class distribution or generalization to every disaster type.

## Safe one-example inference

The default live example is a TRAINING building so it can be checked before
test selection:

```bash
python scripts/predict_specialist.py --checkpoint results/xbd_shared_v1/fine_tune_best.pt --manifest manifests/xbd_shared_v1/train.jsonl --index 0 --device mps
```

A test example is blocked until its candidate set has been selected. The model
and xBD imagery must be available on the demonstration machine; weights are
not committed to Git. The original seed-346 checkpoints remain in the original
checkout and are not overwritten by this corrected run.

## Verified corrected run

Head training completed 9 epochs in 251.7
seconds, selecting epoch 6 (validation macro-F1 0.604131).
Partial fine-tuning completed 8 epochs in 255.5
seconds, selecting epoch 5 (validation macro-F1 0.649893).
Both used MPS. The recorded model-state audit confirms frozen BN statistics and
affine parameters, a fully frozen head-stage backbone, and fine-tuning changes
restricted to layer4 and the head. A one-training-building live inference passed.

Generate training/validation curves without test access using:

```bash
python -m pip install -e '.[analysis]'
python scripts/plot_specialist.py --training-only
```

The figure and compact histories are committed in `artifacts/xbd_shared_v1/`.
On the balanced 400-building test, the frozen-backbone model reached 0.5025
accuracy (201/400) and 0.4960 macro-F1. The fine-tuned model reached 0.5325
accuracy (213/400) and 0.5261 macro-F1. The two predictions CSVs, metric
JSONs, confusion matrices, comparison table, and selected example sheet are
also committed there. The previously stated validation values are separate
from these test measurements.
