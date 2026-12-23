<h1 align="center">What, Where, Why: Explainable Weight-Space Debiasing of Vision-Language Models</h1>

<p align="center">
Matteo Morellini, Francesco Gentile, Davide Talon, Elisa Ricci, Lorenzo Vaquero<br>
University of Trento · Fondazione Bruno Kessler
</p>

<div align="center">

[![arXiv](https://img.shields.io/badge/arXiv-2612.18990-b31b1b?logo=arxiv&logoColor=white)][paper]
[![Project page](https://img.shields.io/badge/Project-page-4c2a6b)][page]
[![Weights](https://img.shields.io/badge/Weights-Google_Drive-4285f4?logo=googledrive&logoColor=white)][weights]
[![Python 3.12+](https://img.shields.io/badge/Python-3.12+-3776ab?logo=python&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-2e7d32)](LICENSE)

</div>

**WεFix names the shortcuts CLIP uses, traces them to components inside its attention heads and
removes them with one edit to its weights.** It is not told what the bias is, and the edit needs no
retraining and adds no work at inference.

<p align="center">
<img src="docs/figures/overview.png" width="560" alt="Post-hoc debiasing needs the bias in advance and does not edit CLIP. Interpretability methods edit the weights but also need the bias. WεFix starts from the class names and answers what the bias is, where it sits and why it matters, then edits the weights.">
</p>

Put a landbird on water and CLIP may call it a waterbird. The model answers from something that
usually comes with the class, the water, rather than from the class itself. WεFix asks three
questions about such a shortcut, then fixes it:

- **What?** An LLM describes scenes for each class. The words that separate the two sets of scenes
  name the shortcut. The LLM is never asked about bias.
- **Where?** Each attention head of the last four layers splits into read–write components. WεFix
  finds the ones that respond to those words.
- **Why?** These components read the surroundings and push the prediction toward one class, while
  carrying little about the class itself.
- **Fix.** The response of each selected component is replaced with its average over general images,
  in closed form.

<p align="center">
<img src="docs/figures/method.png" alt="The seven steps of WεFix: naming the shortcut from class descriptions, locating the attention-head components that read it and push the decision, and resetting the top components to their average.">
</p>

WεFix starts from class and subclass names and uses no task images to find the shortcut. **WεFix+**
uses unlabeled task images in place of the generated descriptions. Both use validation data only to
choose how many components to edit. The [project page][page] explains the method with interactive
figures.

## Results

Worst-group accuracy (%), averaged over nine CLIP backbones per benchmark. The last column is the
overall accuracy, averaged over the 27 settings.

| Method | Waterbirds | CelebA | UrbanCars | Average | Accuracy |
|---|---:|---:|---:|---:|---:|
| CLIP (unedited) | 45.4 | 63.8 | 50.4 | 53.2 | 82.3 |
| *Not given the bias* | | | | | |
| B2T | 48.8 | 66.0 | 51.5 | 55.4 | 82.1 |
| DIAL+ | 41.4 | 58.3 | 56.7 | 52.1 | 84.0 |
| RoboShot | 44.0 | 61.0 | 41.8 | 48.9 | 81.2 |
| TTR | 51.6 | 39.9 | 52.1 | 47.9 | 77.3 |
| **WεFix** | 54.5 | 79.0 | 66.7 | 66.7 | 85.0 |
| **WεFix+** | 54.4 | 80.0 | 69.7 | 68.0 | 85.6 |
| *Given the bias* | | | | | |
| Orth-Cali | 64.8 | 78.3 | 76.7 | 73.3 | 85.2 |
| PRISM-mini | 53.4 | 73.8 | 74.8 | 67.3 | 84.5 |
| TIE\* | 58.5 | 74.1 | 67.4 | 66.7 | 84.5 |
| SITH | 41.1 | 63.1 | 54.1 | 52.8 | 82.6 |
| TextSpan | 49.2 | 56.4 | 53.9 | 53.1 | 83.6 |

WεFix raises worst-group accuracy in 23 of the 27 settings, leaves it unchanged in two and lowers it
in two, by at most 1.4 points. WεFix+ raises it in 26 and lowers it in one, by 3.4 points. The same
CelebA edit can also reduce gender skew in face retrieval; see the [paper][paper].

## Installation

Python 3.12 or later and a CUDA GPU are needed. The paper's runs used one NVIDIA A100.

```bash
git clone https://github.com/MatteoMorellini/WeFix.git && cd WeFix
pip install -e .
```

If your GPU driver is older than the default PyTorch build, first install a
[build for your CUDA version](https://pytorch.org/get-started/locally/). To use the versions of the
paper, run `pip install -r requirements-paper.txt` before the command above. OpenCLIP must stay below
version 4, which changed the attention layers that WεFix edits.

## Weights

Download `WeFix_weights.tar.gz` from [Google Drive][weights] and unpack it as `artifacts/`:

```bash
mkdir -p artifacts && tar -xzf WeFix_weights.tar.gz -C artifacts --strip-components=1
```

It holds the LoRA adapters of the fine-tuned CelebA and UrbanCars models, the LLM descriptions,
the named directions, the reference constants and the frozen inputs of the baselines. The
pretrained CLIP weights are downloaded by OpenCLIP. Every file can also be recomputed: a stage
whose output is missing from `artifacts/` runs, and one whose output is there is skipped.

## Data

```bash
bash scripts/download_data.sh waterbirds celeba
```

UrbanCars has no public copy and is generated with its authors' code. See [docs/DATA.md](docs/DATA.md).

## Quick start

Debias CelebA's ViT-B/32 and evaluate it (about two minutes with the weights bundle):

```bash
wefix run --benchmark celeba --backbone ViT-B-32/openai
```

This writes metrics, predictions and component scores to `results/celeba_ViT-B-32_openai/`. Then
save the debiased model as ordinary OpenCLIP weights:

```bash
wefix export --benchmark celeba --backbone ViT-B-32/openai --method wefix
```

```python
import open_clip, torch

model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32", pretrained="openai", force_quick_gelu=True
)
model.load_state_dict(torch.load("results/celeba_ViT-B-32_openai/wefix_open_clip.pt"))
```

See which words and which components were selected:

```bash
wefix explain words --benchmark waterbirds --backbone ViT-L-14/laion2b_s32b_b82k
```

## Reproducing the paper

`wefix run` without options evaluates the 27 settings of Tab. 1. [docs/REPRODUCE.md](docs/REPRODUCE.md)
gives the command, the expected numbers and the running time of every table and figure.

```bash
wefix run
wefix report --compare expected/classification.csv
```

## Repository

```
src/wefix/
├── naming/        # stage 1: descriptions, word ranking, attribute directions
├── locating/      # stage 2: component scores
├── removing/      # stage 3: rank-one components, mean ablation
├── clip/          # OpenCLIP and timm image encoders, LoRA adapters
├── benchmarks/    # Waterbirds, CelebA, UrbanCars
├── finetuning/    # LoRA fine-tuning that induces the shortcut
├── evaluation/    # group metrics, budget selection
├── baselines/     # the nine comparison methods
├── retrieval/     # face retrieval
├── studies/       # ablations and supplementary studies
└── analysis/      # words, component concepts, images, saliency
```

To use WεFix on your own classes, subclass `BaseBenchmark` in `src/wefix/benchmarks/`, add its name
to `BENCHMARK` in `src/wefix/_settings.py` and to the registry in `benchmarks/__init__.py`, and
generate its descriptions with `wefix describe --benchmark NAME`.

## Citation

```bibtex
@misc{morellini2026wefix,
  title  = {What, Where, Why: Explainable Weight-Space
            Debiasing of Vision-Language Models},
  author = {Morellini, Matteo and Gentile, Francesco and
            Talon, Davide and Ricci, Elisa and Vaquero, Lorenzo},
  year   = {2026},
  eprint = {2612.18990},
  archivePrefix = {arXiv}
}
```

## License and acknowledgments

The code is released under the [MIT license](LICENSE). The weight decomposition builds on
[SITH](https://github.com/frangente/SITH). Third-party material and its licenses are listed in
[docs/DATA.md](docs/DATA.md#third-party-material). Funding is acknowledged in the [paper][paper].

[paper]: https://arxiv.org/abs/2612.18990
[page]: https://matteomorellini.github.io/research/wefix/
[weights]: https://drive.google.com/drive/folders/10aBomQZ4cFZfCYqPBuFZ2tYSo9zOrtyQ?usp=sharing
