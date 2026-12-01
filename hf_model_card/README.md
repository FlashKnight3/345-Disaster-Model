---
tags:
  - satellite-imagery
  - disaster-response
  - building-damage
  - paired-images
  - pytorch
---

> Historical seed-346 exploratory run. Superseded for the final shared comparison by `manifests/xbd_shared_v1/`. These results/checkpoints must not be presented as canonical seed-345 results.

# Paired ResNet18 xBD building damage classifier

This model was trained by **Rayaan Damani and Prad Chebolu** for a Rice
University COMP 345 term project. It is a four-class, image-only classifier for
a target building shown in paired satellite crops from before and after a
disaster. The full code, split manifests, and saved numerical results are in
[the project repository](https://github.com/FlashKnight3/345-Disaster-Model).

## Model and inputs

Both 256 x 256 RGB crops pass through the **same** ImageNet-pretrained ResNet18
encoder. The original 1,000-class layer is removed. Two 512-dimensional
embeddings are concatenated, then classified with
`Linear(1024,256) -> ReLU -> Dropout(0.3) -> Linear(256,4)`.
The label order is: `no damage`, `minor damage`, `major damage`, `destroyed`.
The yellow rectangle in each crop identifies the target building; it does not
indicate the damage label. Inputs are normalized with ImageNet mean
`[0.485, 0.456, 0.406]` and standard deviation `[0.229, 0.224, 0.225]`.
The model requires **both** images and does not include building detection.

## Training data and procedure

The source is the [xBD/xView2 dataset](https://xview2.org/dataset): paired
satellite imagery and building-level damage annotations. The local xBD
training archive supplied 50,836 pairs passing the project crop filters.
The released model used 4,000 class-balanced training buildings (1,000 per
class), 400 validation buildings, and a held-out 400-building test (100 per
class). Entire satellite scenes and geographically related scene groups were
assigned together; the 12-building midterm pilot scenes were outside
validation and test. Exact assignments and IDs are in the project repository.
No source satellite imagery is included with these weights.

First, the ResNet18 backbone was frozen while the four-class head trained for
10 epochs with AdamW, unweighted cross-entropy, batch size 32, learning rate
`1e-3`, and paired geometric augmentation. The checkpoint with best validation
macro-F1 was selected at epoch 8. Next, the final ResNet18 residual block and
head were fine-tuned for 8 epochs using learning rates `1e-5` and `1e-4`,
respectively. Batch-normalization statistics and affine parameters remained
frozen. The best fine-tuned checkpoint was selected at epoch 8. Seed: 346.
Training used PyTorch 2.14.1, torchvision 0.29.1, and MPS on an Apple M3 Pro.

## Evaluation

The test set was held out from training, validation, checkpoint selection, and
hyperparameter choices. The partially fine-tuned model achieved **63.5%
accuracy (254/400)** and **0.6307 macro-F1** on the class-balanced test.

| xBD class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| No damage | 0.628 | 0.710 | 0.667 | 100 |
| Minor damage | 0.558 | 0.480 | 0.516 | 100 |
| Major damage | 0.585 | 0.550 | 0.567 | 100 |
| Destroyed | 0.748 | 0.800 | 0.773 | 100 |

The frozen-backbone/learned-head version achieved 58.75% accuracy and 0.5795
macro-F1 on the same 400 buildings. The [saved prediction and metric
files](https://github.com/FlashKnight3/345-Disaster-Model/tree/prad/tasks/artifacts/specialist_v1)
provide full confusion matrices, per-building predictions, and checkpoint
hashes. The fine-tuned checkpoint SHA-256 is
`86e377f692694358607e66bc59707f23ba3aa9f62dfbb9cfd1c92ad57717bd74`.

## Intended use and limitations

This is an educational research baseline for studying visual damage
classification and comparison with a vision-language model. It is **not** a
validated tool for emergency response, safety decisions, or estimating loss.
Some targets are tiny or obscured by trees, smoke, or clouds. Damage classes
and disaster types are uneven in the source archive; the balanced test does
not estimate accuracy under the natural distribution. The geographic grouping
uses labeled-building extents, so it cannot rule out every possible overlap
outside those extents. The four-class softmax values are not calibrated
probabilities of correctness.

## Loading

The checkpoint contains a PyTorch `state_dict` and metadata. Install the
project code and use `PairedResNet18(pretrained=False)` from
`disaster_model.specialist`, load the checkpoint's `state_dict`, call
`set_stage("fine_tune")`, then `eval()`. The repository's
`scripts/predict_specialist.py` is a complete one-pair example. The model
expects xBD-style cropped and marked pairs; the xBD imagery must be obtained
separately from the data provider.
