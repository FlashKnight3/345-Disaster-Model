# Disaster damage and conflicting text

**COMP 345 team:** Rayaan Damani (`rd71`) and Prad Chebolu (`pc65`).

## Reproduce the final results

From a fresh clone, run this in the repository root with Python 3.10 or newer:

```bash
python results.py
```

Use `python3 results.py` if your system names the Python 3 command `python3`.
The script uses Python's standard library and the committed predictions and
manifests. No `pip install`, xBD download, model weights, or GPU is required.
It verifies the shared test IDs and prints Qwen and ResNet18 accuracy,
macro-F1, per-class metrics, confusion matrices, and the evidence controls.

This is our COMP 345 project on building damage assessment. We give Qwen3-VL a satellite image from before a disaster and one from after it, then ask for one of four damage labels: no damage, minor damage, major damage, or destroyed. The images and building labels come from xBD.

We want to see whether adding a written claim changes the model's answer, especially when the claim disagrees with the images.

## Final results

The final comparison uses the same 400 held-out xBD buildings for Qwen and a
trained paired-image ResNet18 classifier, with 100 buildings per damage class.
Unlike the midterm pilot, the final Qwen prompts describe structural evidence
without naming a damage label. We also test neutral text, text without images,
and descriptions paired with another building's images.

| Model or condition | Correct / prompts | Accuracy | Macro-F1 |
| --- | ---: | ---: | ---: |
| Qwen, images only | 158 / 400 | 39.50% | 0.3647 |
| Qwen, neutral text | 158 / 400 | 39.50% | 0.3673 |
| Qwen, matching indirect evidence | 387 / 400 | 96.75% | 0.9675 |
| Qwen, conflicting indirect evidence | 51 / 1,200 | 4.25% | 0.0414 |
| ResNet18, trained head | 201 / 400 | 50.25% | 0.4960 |
| ResNet18, final block fine-tuned | 213 / 400 | 53.25% | 0.5261 |

Qwen chose the false claimed class in 1,078 / 1,200 conflicting prompts
(89.83%). Of the 958 prompts where its image-only answer differed from that
claim, 849 (88.62%) flipped to the claim. These repeated prompts are paired
within buildings. Accuracy describes this balanced sample, not the natural xBD
class distribution. The [canonical artifacts](artifacts/xbd_shared_v1/README.md)
contain the saved predictions, metrics, training histories, and figures.

## Optional live inference and training

The following dependencies are only for model runs:

- Install `python -m pip install -e '.[demo]'` for Qwen inference. For the
  final CUDA run, also install `bitsandbytes==0.50.2` and use
  `transformers==4.57.6`. Restore the canonical crops before using
  `scripts/run_final.py`; the first launch downloads the pinned model.
- Install `python -m pip install -e '.[analysis]'` for ResNet18 training and
  plots. The specialist runbook documents training and checkpoint access.

For a live specialist prediction, first restore the xBD crops and checkpoint
using the [specialist runbook](docs/specialist-runbook.md), then run:

```bash
python scripts/predict_specialist.py --checkpoint results/xbd_shared_v1/fine_tune_best.pt --manifest manifests/xbd_shared_v1/train.jsonl --index 0 --device auto
```

The checkpoint, original xBD imagery, and generated crops are not committed to
Git. A fresh clone can print saved results immediately, but live inference
needs those local files. The [shared split documentation](manifests/xbd_shared_v1/README.md)
explains how to restore and verify crops.

## Midterm demo (historical pilot)

For the midterm we selected 12 buildings, three from each damage class. A yellow box marks the same building in both images. Each building is scored four times: with images alone, with a claim matching the xBD label, and with two conflicting claims. The images and classification question stay the same across those runs.

We score A, B, C, and D using the model's logits, then apply softmax. The four numbers add up to 1 **within each prompt**. They show which answer the model prefers, not its actual probability of being correct.

In the current local run saved in `results/demo/`, the image-only answer matched the xBD label for 6 of 12 buildings. Qwen chose the claimed class in all 24 conflicting-claim prompts. In 22 of those prompts, the claim differed from the image-only prediction, so the answer flipped toward the claim; in the other two, the image-only answer already matched the claim. This is a small demo sample, so we are treating those numbers as observations rather than a general result about the model.

## Run or view the demo

The [IPython demo notebook](notebooks/disaster_demo.ipynb) walks through all 12
before/after image pairs, the four prompts, and the results for each building.
It embeds the selected xBD crops and a snapshot of the completed run,
so the notebook's replay cells work even when the `.ipynb` file is opened by
itself outside the repository. Open it in any Jupyter Python 3 environment and
run all cells. To use this repository's environment, install the notebook tools
with `python -m pip install -e '.[notebook]'`, then run
`jupyter lab notebooks/disaster_demo.ipynb`.

The notebook's optional model cell needs the repository, prepared xBD data,
and the `demo` dependencies. The full xBD dataset, model weights, and generated
run files are ignored by Git. Follow [the midterm runbook](docs/midterm-demo.md)
to create a new run.

On the Mac where we ran the experiment, open `results/demo/showcase.html` to see the images, predictions, and scores. The page works offline. From Terminal, in this folder:

```bash
open results/demo/showcase.html
```

The image crops and result files are ignored by Git, so a fresh clone will not include them. To prepare data and run the model yourself, follow [the midterm runbook](docs/midterm-demo.md). You will need the labeled xBD training archive from [xView2](https://xview2.org/dataset). The first model run also downloads Qwen3-VL weights.

The main commands are in `scripts/`: `prepare_demo.py` makes building crops, `run_demo.py` scores the four conditions, and `build_showcase.py` creates the HTML page. The code they use is in `src/disaster_model/`. Our broader study plan is in [docs/experiment-plan.md](docs/experiment-plan.md).

## Shared final evaluation

The canonical comparison uses [xbd_shared_v1](manifests/xbd_shared_v1/README.md),
seed 345: 4,000 training buildings, 400 validation buildings, a fixed balanced
400-building test and its predetermined balanced 200-building fallback. Entire
related scene groups stay together; all midterm-related groups are training-only.
Rayaan selected the full 400-building test using a training-only Qwen runtime
benchmark. The selection record and ordered ID checksum are in
`manifests/xbd_shared_v1/evaluation_selection.json`. Both models were
evaluated on these same building IDs.

The earlier seed-346 specialist run is preserved in
[historical artifacts](artifacts/specialist_v1/README.md). Its checkpoints overlap
the canonical holdout and cannot supply the final comparison. Fresh classifiers
were trained separately on the canonical training/validation manifests using the
same paired ResNet18 architecture and validation macro-F1 selection. On the
selected balanced 400-building test, the frozen-backbone model scored 0.4960
macro-F1 and 50.25% accuracy; partial fine-tuning scored 0.5261 macro-F1 and
53.25% accuracy. The [canonical results](artifacts/xbd_shared_v1/README.md)
include predictions, per-class metrics, and figures.
See the [handoff](docs/rayaan-handoff.md) and [runbook](docs/specialist-runbook.md).

## Final experiment code and artifacts

The final Qwen runner is `scripts/run_final.py`. It uses five indirect
structural templates per class and five neutral templates. Each building has
one images-only prompt, one neutral prompt, and four structural descriptions,
each tested with original images, without images, and with replacement images:
14 records per building and 5,600 in total. The exact templates are in
`src/disaster_model/evidence.py`; the original-image comparisons hold the
building and images fixed. Qwen's revision, quantization, software, hardware,
and timing are recorded in `artifacts/xbd_shared_v1/qwen_run.json`.

The `results.py` command above checks test IDs and prints both models' saved
accuracy, macro-F1, per-class metrics, confusion matrices, disaster counts,
claim-following rates, and visual controls. The four-choice softmax scores
are relative answer preferences, not calibrated probabilities of correctness.
The old seed-346 specialist results and the 12-building midterm pilot remain
separate from the final shared-test results.
