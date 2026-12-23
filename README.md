# WeFix: Explainable Weight-Space Debiasing of Vision-Language Models

Code for the paper **What, Where, Why: Explainable Weight-Space Debiasing of Vision-Language Models**
by Matteo Morellini, Francesco Gentile, Davide Talon, Elisa Ricci and Lorenzo Vaquero.

[Project page](https://matteomorellini.github.io/WeFix) · [Weights (Google Drive)](GOOGLE_DRIVE_LINK)

WeFix finds and removes the shortcuts a CLIP classifier relies on, starting from the class
names alone. It works in three stages:

1. **Naming (what).** An LLM describes the classes; words that vary with the class in those
   descriptions name the spurious attribute.
2. **Locating (where, why).** Every attention head of the last four layers is split into rank-one
   components, which are scored by how much they turn the attribute into class evidence.
3. **Removing.** The highest-scoring components are replaced by their mean, in closed form.

WeFix needs no task images and no knowledge of the bias. **WeFix+** also uses unlabeled task images.
Both choose only the number of removed components, on a validation set.

| Worst-group accuracy (accuracy), mean of 9 backbones | Waterbirds | CelebA | UrbanCars | Average |
|---|---|---|---|---|
| CLIP | 45.4 | 63.8 | 50.4 | 53.2 (82.3) |
| WeFix | 54.5 | 79.0 | 66.7 | 66.7 (85.0) |
| WeFix+ | 54.4 | 80.0 | 69.7 | 68.0 (85.6) |

## Installation

Python 3.12 or later and a CUDA GPU are needed. The paper's runs used one NVIDIA A100.

```bash
git clone https://github.com/matteomorellini/WeFix.git && cd WeFix
pip install -e .
```

If your GPU driver is older than the default PyTorch build, first install a
[build for your CUDA version](https://pytorch.org/get-started/locally/). To use the versions of the
paper, run `pip install -r requirements-paper.txt` before the command above. OpenCLIP must stay below
version 4, which changed the attention layers that WeFix edits.

## Weights

Download `WeFix_weights.tar.gz` from [Google Drive](GOOGLE_DRIVE_LINK) and unpack it as `artifacts/`:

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

To use WeFix on your own classes, subclass `BaseBenchmark` in `src/wefix/benchmarks/`, add its name
to `BENCHMARK` in `src/wefix/_settings.py` and to the registry in `benchmarks/__init__.py`, and
generate its descriptions with `wefix describe --benchmark NAME`.

## Citation

```bibtex
@article{morellini2026wefix,
  title  = {What, Where, Why: Explainable Weight-Space Debiasing of Vision-Language Models},
  author = {Morellini, Matteo and Gentile, Francesco and Talon, Davide and Ricci, Elisa and Vaquero, Lorenzo},
  year   = {2026}
}
```

## License and acknowledgements

The code is released under the [MIT license](LICENSE). The weight decomposition builds on
[SITH](https://github.com/frangente/SITH). Third-party material and its licenses are listed in
[docs/DATA.md](docs/DATA.md#third-party-material).
