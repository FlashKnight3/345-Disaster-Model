# Multimodal Disaster Damage Assessment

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

## Final results

We tested how written descriptions change Qwen3-VL's building damage
predictions from before-and-after satellite images. The final evaluation
is complete. Qwen and both paired-image ResNet18 checkpoints were evaluated
on the same 400 held-out xBD buildings, with 100 per damage class.
The Qwen prompts describe physical evidence without naming the damage
label. The controls add neutral text, remove images, or swap the image pair.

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

## Experiment and data

We evaluated Qwen3-VL and both paired-image ResNet18 checkpoints on the
same 400 held-out xBD buildings. The seed-345 split contains 4,000 training
and 400 validation buildings. Related satellite scenes stay together.
The [split documentation](manifests/xbd_shared_v1/README.md) records the
sampling procedure, crop regeneration commands, and test-ID checksum.

The [Qwen runner](scripts/run_final.py) scores 14 prompts per building.
It uses five indirect descriptions per damage class and five length-matched
neutral sentences. Each building receives one matching and three conflicting
descriptions, each tested with its original images, without images, and
with a replacement image pair. The [template bank](src/disaster_model/evidence.py)
and [recorded Qwen settings](artifacts/xbd_shared_v1/qwen_run.json) specify
the exact wording and inference configuration.

## Optional model runs

The grading command above needs only Python. To run models or regenerate data:

- **Qwen:** Install `python -m pip install -e '.[demo]'` and, for the final
  4-bit CUDA configuration, install `transformers==4.57.6` and
  `bitsandbytes==0.50.2`. Restore the crops using the
  [split documentation](manifests/xbd_shared_v1/README.md). The first run
  downloads the pinned Qwen weights. The final inference command is
  `python scripts/run_final.py test --load-in-4bit --output results/qwen-test-400`.
- **ResNet18:** Install `python -m pip install -e '.[analysis]'` and follow
  the [specialist runbook](docs/specialist-runbook.md) for training,
  evaluation, and single-pair inference. Model checkpoints, raw xBD imagery,
  and generated crops are stored outside the tracked repository.
