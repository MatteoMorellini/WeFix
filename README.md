<h1 align="center">WεFix — What, Where, Why: Explainable Weight-Space Debiasing of Vision-Language Models</h1>

<p align="center">
<a href="https://matteomorellini.github.io">Matteo Morellini</a>,
<a href="https://frangente.dev">Francesco Gentile</a>,
<a href="https://scholar.google.com/citations?user=IiMwp7EAAAAJ">Davide Talon</a>,
<a href="https://scholar.google.com/citations?user=xf1T870AAAAJ">Elisa Ricci</a>,
<a href="https://scholar.google.com/citations?user=G0ZcGDYAAAAJ">Lorenzo Vaquero</a><br>
University of Trento · Fondazione Bruno Kessler
</p>

<div align="center">

[![arXiv 2612.18990](https://img.shields.io/badge/arXiv_2612.18990-b31b1b?style=flat-square&logo=arxiv&logoColor=white)][paper]
[![Project page](https://img.shields.io/badge/Project_page-4b2f68?style=flat-square)][page]
[![Weights on Google Drive](https://img.shields.io/badge/Weights-0b57d0?style=flat-square&logo=googledrive&logoColor=white)][weights]
[![Python 3.12 or later](https://img.shields.io/badge/Python_3.12+-57606a?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![MIT license](https://img.shields.io/badge/MIT_license-57606a?style=flat-square)](LICENSE)

</div>

**WεFix names the shortcuts CLIP uses, traces them to components inside its attention heads and
removes them with one edit to its weights.** It is not told what the bias is. The edit needs no
retraining and adds no work at inference.

<p align="center">
<img src="docs/figures/overview.png" width="560" alt="Post-hoc debiasing needs the bias in advance and does not edit CLIP. Interpretability methods edit the weights but also need the bias. WεFix starts from the class names and answers what the bias is, where it sits and why it matters, then edits the weights.">
</p>

## How it works

Put a landbird on water and CLIP may call it a waterbird. The water usually comes with the class, and
CLIP uses it as a shortcut. WεFix asks three questions about the shortcut, then removes it:

- **What is it?** An LLM describes scenes for each class, without being asked about bias. The words
  that separate the two sets of scenes name the shortcut.
- **Where is it?** Each attention head of the last four layers splits into rank-one components. A
  component reads one direction of the image representation and writes another. WεFix finds the
  components that read the shortcut.
- **Why does it matter?** The components WεFix selects also push the prediction toward one class, and
  they carry little about the class itself.
- **Fix.** WεFix replaces what each selected component reads with its average over 10,000 general
  images, in closed form.

<p align="center">
<img src="docs/figures/method.png" alt="The seven steps of WεFix: naming the shortcut from class descriptions, locating the attention-head components that read it and push the decision, and resetting the top components to their average.">
</p>

WεFix finds the shortcut from class and subclass names alone. **WεFix+** replaces the LLM's scenes
with unlabeled task images. Both use validation data only to choose how many components
to edit. The [project page][page] explains each step with interactive figures.

## Results

We tested each of three benchmarks on nine CLIP backbones, which gives 27 settings. The table shows
worst-group accuracy (%): the lowest accuracy over the groups defined by class and attribute, such as
landbirds on water. Bold marks the best result among the methods that are not given the bias.

| Method | Waterbirds | CelebA | UrbanCars | All 27 settings | Overall accuracy |
|---|---:|---:|---:|---:|---:|
| CLIP (unedited) | 45.4 | 63.8 | 50.4 | 53.2 | 82.3 |
| *Not given the bias* | | | | | |
| B2T | 48.8 | 66.0 | 51.5 | 55.4 | 82.1 |
| DIAL+ | 41.4 | 58.3 | 56.7 | 52.1 | 84.0 |
| RoboShot | 44.0 | 61.0 | 41.8 | 48.9 | 81.2 |
| TTR | 51.6 | 39.9 | 52.1 | 47.9 | 77.3 |
| WεFix | **54.5** | 79.0 | 66.7 | 66.7 | 85.0 |
| WεFix+ | 54.4 | **80.0** | **69.7** | **68.0** | **85.6** |
| *Given the bias* | | | | | |
| Orth-Cali | 64.8 | 78.3 | 76.7 | 73.3 | 85.2 |
| PRISM-mini | 53.4 | 73.8 | 74.8 | 67.3 | 84.5 |
| TIE\* | 58.5 | 74.1 | 67.4 | 66.7 | 84.5 |
| SITH | 41.1 | 63.1 | 54.1 | 52.8 | 82.6 |
| TextSpan | 49.2 | 56.4 | 53.9 | 53.1 | 83.6 |

WεFix raised worst-group accuracy in 23 settings, left it unchanged in two and lowered it in two, by at
most 1.4 points. WεFix+ raised it in 26 settings and lowered it in one, by 3.4 points.

We also reused the CelebA edit, unchanged, for face retrieval with two backbones and three image
pools. WεFix+ lowered the gender skew (KL@500) of the results in all six cases.

## Installation

WεFix needs Python 3.12 or later and a CUDA GPU. We ran the paper's experiments on NVIDIA A100 GPUs.

```bash
git clone https://github.com/MatteoMorellini/WeFix.git && cd WeFix
pip install -e .
```

- **Exact versions of the paper:** run `pip install -r requirements-paper.txt` before `pip install -e .`.
- **Older GPU driver:** first install the [PyTorch build for your CUDA version][pytorch].
- **OpenCLIP:** keep it below version 4, which changed the attention layers that WεFix edits.

## Weights

Download `WeFix_weights.tar.gz` from [Google Drive][weights] and unpack it as `artifacts/`:

```bash
mkdir -p artifacts && tar -xzf WeFix_weights.tar.gz -C artifacts --strip-components=1
```

The archive (402 MB) holds the LoRA adapters of the fine-tuned CelebA and UrbanCars models, the LLM
descriptions, the directions found by WεFix, the averages used by the edit and the inputs of the
comparison methods. OpenCLIP downloads the pretrained CLIP weights.

Most files can also be recomputed: `wefix` skips a stage whose output is in `artifacts/` and runs it
otherwise. [docs/REPRODUCE.md](docs/REPRODUCE.md) lists the exceptions.

## Data

Download Waterbirds and CelebA:

```bash
bash scripts/download_data.sh waterbirds celeba
```

UrbanCars has no public copy, so you generate it with its authors' code. [docs/DATA.md](docs/DATA.md)
explains how.

## Quick start

Debias a CelebA classifier (ViT-B/32) and evaluate it. With the weights archive this takes about two
minutes on an A100:

```bash
wefix run --benchmark celeba --backbone ViT-B-32/openai
```

The command writes metrics, predictions and component scores to `results/celeba_ViT-B-32_openai/`.

Save the debiased model as ordinary OpenCLIP weights:

```bash
wefix export --benchmark celeba --backbone ViT-B-32/openai --method wefix
```

Load it like any other OpenCLIP model:

```python
import open_clip, torch

model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32", pretrained="openai", force_quick_gelu=True
)
model.load_state_dict(torch.load("results/celeba_ViT-B-32_openai/wefix_open_clip.pt"))
```

See which words name the shortcut:

```bash
wefix explain words --benchmark waterbirds --backbone ViT-L-14/laion2b_s32b_b82k
```

## Reproducing the paper

Without options, `wefix run` evaluates CLIP, WεFix and WεFix+ in all 27 settings. `wefix report` then
compares your results with ours:

```bash
wefix run
wefix report --compare expected/classification.csv
```

[docs/REPRODUCE.md](docs/REPRODUCE.md) gives the command and running time for each table and figure. It
also lists the details that the paper abbreviates.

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

To use WεFix on your own classes:

1. Subclass `BaseBenchmark` in `src/wefix/benchmarks/`.
2. Add its name to `BENCHMARK` in `src/wefix/_settings.py` and to the registry in
   `src/wefix/benchmarks/__init__.py`.
3. Generate its descriptions with `wefix describe --benchmark NAME`.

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

We release the code under the [MIT license](LICENSE). The weight decomposition builds on
[SITH](https://github.com/frangente/SITH). [docs/DATA.md](docs/DATA.md#third-party-material) lists
third-party material and its licenses, and the [paper][paper] acknowledges our funding.

[paper]: https://arxiv.org/abs/2612.18990
[page]: https://matteomorellini.github.io/research/wefix/
[weights]: https://drive.google.com/drive/folders/10aBomQZ4cFZfCYqPBuFZ2tYSo9zOrtyQ?usp=sharing
[pytorch]: https://pytorch.org/get-started/locally/
