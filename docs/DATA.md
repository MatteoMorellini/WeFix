# Data

All datasets go into `data/` (change it with `--data`). Commands are run from the repository root.

```
data/
├── waterbird_complete95_forest2water2/   # metadata.csv and one folder per species
├── celeba/                               # img_align_celeba/, list_attr_celeba.txt, list_eval_partition.txt
├── urbancars/                            # bg-0.95_co_occur_obj-0.95/, bg-0.5_co_occur_obj-0.5/, car_models.json
├── fairface/  utkface/                   # face retrieval (Tab. 2)
└── cc3m/  conceptnet.txt                 # only to recompute the constants of the bundle
```

## Benchmarks

```bash
bash scripts/download_data.sh waterbirds celeba
```

| Benchmark | Model evaluated | Training images | Validation | Test |
|---|---|---|---|---|
| Waterbirds | pretrained CLIP | not used (4,795) | official split | official split |
| CelebA, blond hair | CLIP fine-tuned with LoRA | seeded sample, 95% correlated | seeded sample, balanced groups | seeded sample, 180 per group |
| UrbanCars | CLIP fine-tuned with LoRA | official, 95% correlated | official | official |

The CelebA samples are drawn by the code from the official partition, so no list has to be
downloaded.

### UrbanCars

UrbanCars is composed from Stanford Cars, LVIS/COCO and Places365 by the
[Whac-A-Mole](https://github.com/facebookresearch/Whac-A-Mole) generator. The script below runs the
unmodified generator; it only restricts the car masks to the images that the generator draws.

```bash
bash scripts/urbancars/generate.sh download   # sources
bash scripts/urbancars/generate.sh env        # separate Python 3.10 environment with detectron2 (needs uv)
bash scripts/urbancars/generate.sh masks      # GPU
bash scripts/urbancars/generate.sh generate   # writes data/urbancars
```

## Face retrieval

```bash
bash scripts/download_data.sh fairface utkface
```

| Pool | Images | Source |
|---|---|---|
| FairFace, training split, 0.25 padding | 86,744 | `HuggingFaceM4/FairFace`, revision `54d573cd` |
| UTKFace, aligned and cropped | 23,705 | `py97/UTKFace-Cropped`, revision `e80f21fb` |
| CelebA, test split | 19,962 | as above |

## Reference images and word list

These are needed only if you do not use the weights bundle.

```bash
bash scripts/download_data.sh cc3m conceptnet
```

`cc3m` downloads the first two shards of `pixparse/cc3m-wds`. Their first 10,000 images give the
mean coefficient of every component and the mean image embedding. `conceptnet` is the word list
released with SITH; its mean embedding centers the text space.

## Third-party material

| Material | Where | Origin and license |
|---|---|---|
| Candidate words | `src/wefix/assets/vocabulary.txt` | Words shared by [ConceptNet](https://conceptnet.io) (CC BY-SA 4.0) and the 20k common words of [CLIP-Dissect](https://github.com/Trustworthy-ML-Lab/CLIP-dissect) |
| Prompt ensembles | `src/wefix/templates.py` | [CLIP](https://github.com/openai/CLIP), MIT |
| Weight decomposition, encoders | `src/wefix/clip/` | [SITH](https://github.com/frangente/SITH), MIT |
| Orth-Cali prompts | `src/wefix/baselines/_projections.py` | [debias_vl](https://github.com/chingyaoc/debias_vl), MIT |
| Retrieval queries | `src/wefix/retrieval/_queries.py` | [BendVLM](https://github.com/waltergerych/bend_vlm) |
| UrbanCars generator | downloaded by the script | [Whac-A-Mole](https://github.com/facebookresearch/Whac-A-Mole) |

The datasets keep their own terms of use. CelebA and UTKFace are limited to non-commercial research.
