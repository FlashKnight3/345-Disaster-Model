# Specialist classifier audit (2026-11-30)

This audit describes the local xBD training archive and existing code before the
specialist classifier is trained. It does not change the 12-building midterm run.

## Data and preprocessing

- Source: `data/raw/train/{images,labels}` (ignored by Git). There are 2,799
  paired post-disaster scene image/label filenames in this local archive.
- `src/disaster_model/xbd.py` matches pre/post polygons by building UID,
  requires both images and valid building polygons, excludes targets narrower
  than 24 pixels or unable to fit a crop, and makes 256 x 256 RGB crops with
  24-pixel target padding. It draws a yellow rectangle around the target in
  both images. Its `prepare_sample` function samples buildings independently;
  it does not create train/validation/test splits.
- Applying that code's candidate checks gives **50,836 building pairs in 1,823
  scenes**, with no repeated `scene:uid` IDs. These are automatic eligibility
  counts, not manual image-quality approvals.

| xBD label | Eligible pairs | Scenes containing class |
| --- | ---: | ---: |
| No damage | 37,592 | 1,419 |
| Minor damage | 4,716 | 574 |
| Major damage | 5,560 | 584 |
| Destroyed | 2,968 | 466 |

| Disaster type | No damage | Minor | Major | Destroyed | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Flooding | 9,033 | 1,404 | 4,254 | 124 | 14,815 |
| Wind | 5,801 | 3,229 | 1,074 | 228 | 10,332 |
| Earthquake | 10,217 | 35 | 10 | 1 | 10,263 |
| Fire | 7,323 | 47 | 36 | 1,944 | 9,350 |
| Tsunami | 5,136 | 1 | 186 | 669 | 5,992 |
| Volcano | 82 | 0 | 0 | 2 | 84 |

Damage classes are also uneven **within** disaster types. For example, this
archive has only one eligible minor-damage tsunami building and one eligible
destroyed earthquake building. Per-disaster metrics therefore need denominators
and may be omitted when a subgroup is too small.

All 1,823 eligible scenes have longitude/latitude building polygons in the
post-disaster annotations. Scene IDs can be read from the tile stem before the
colon in `building_id`; geographic coordinates can support a related-tile check.
The existing `data/processed/manifest.jsonl` contains only the 12-building
midterm demo and must not serve as the final test split.

## Local compute and repository

- Branch at audit: `prad/tasks`.
- Apple M3 Pro, 36 GB unified memory; PyTorch 2.14.1 and torchvision 0.29.1
  are installed in `.venv`. PyTorch MPS is available when checked outside the
  filesystem sandbox. Device availability must also be checked in the actual
  training process.
- Approximately 303 GB of disk space was available at audit time. No
  torchvision ResNet18 checkpoint was present in the usual torch cache, so
  obtaining the pretrained weights may require a download.
- `results/demo/`, `data/`, and `tmp/` are ignored by Git. They contain local
  outputs, not files to overwrite for the final experiment.

## Decisions for the final experiment

Create a deterministic scene-level train/validation/test split before training,
inspect geographic proximity between scenes across splits, and publish compact
manifests with the same test building IDs for the specialist and Qwen runs.
Select the specialist checkpoints using validation macro-F1 only. The held-out
test set is used once after both training stages are complete.
