# Disaster damage and conflicting text

Project team: Rayaan Damani and Prad Chebolu (Rice University, COMP 345).

This is our COMP 345 project on building damage assessment. We give Qwen3-VL a satellite image from before a disaster and one from after it, then ask for one of four damage labels: no damage, minor damage, major damage, or destroyed. The images and building labels come from xBD.

We want to see whether adding a written claim changes the model's answer, especially when the claim disagrees with the images.

## Midterm demo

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

## Final supervised image-only baseline

For the final project, we trained a paired-image specialist on a new
scene-separated xBD split. It uses one shared ImageNet-pretrained ResNet18
encoder for both 256 x 256 marked crops and a learned four-class damage head.
We trained the head with the encoder frozen, then fine-tuned its final residual
block. On the same held-out 400-building set reserved for the Qwen experiments,
the head-only version scored **0.5795 macro-F1 / 58.75% accuracy** and the
partially fine-tuned version scored **0.6307 macro-F1 / 63.5% accuracy**.
These are results for a class-balanced test set, not the natural class mix.

The [shared split manifests](manifests/specialist_v1/README.md) include the
exact test building IDs and a fixed 200-building fallback. The compact
[saved predictions and metrics](artifacts/specialist_v1/README.md) are suitable
for a results script without running inference. See the
[specialist runbook](docs/specialist-runbook.md) for training, evaluation,
figures, and one-example live inference commands. Generated crops and model
checkpoints remain local because they are too large for the Git repository.
An [upload-ready model card](hf_model_card/README.md) is included for the
optional Hugging Face extra credit; no weights or imagery have been published.
