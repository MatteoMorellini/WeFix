<h1 align="center">WεFix</h1>

<p align="center">
<b>What, Where, Why: Explainable Weight-Space Debiasing of Vision-Language Models</b><br>
Official code of the paper
</p>

<p align="center">
<a href="https://matteomorellini.github.io">Matteo Morellini</a><sup>1</sup>,
<a href="https://frangente.dev">Francesco Gentile</a><sup>1,2</sup>,
<a href="https://scholar.google.com/citations?user=IiMwp7EAAAAJ">Davide Talon</a><sup>2</sup>,
<a href="https://scholar.google.com/citations?user=xf1T870AAAAJ">Elisa Ricci</a><sup>1,2</sup>,
<a href="https://scholar.google.com/citations?user=G0ZcGDYAAAAJ">Lorenzo Vaquero</a><sup>2</sup><br>
<sup>1</sup> University of Trento &nbsp;&nbsp; <sup>2</sup> Fondazione Bruno Kessler
</p>

<div align="center">

[![arXiv 2612.18990](https://img.shields.io/badge/arXiv_2612.18990-b44578?logo=arxiv&logoColor=white)][paper]
[![Project page](https://img.shields.io/badge/Project_page-6b4c9a)][page]
[![Weights on Google Drive](https://img.shields.io/badge/Weights-2b6cb0?logo=googledrive&logoColor=white)][weights]
[![Python 3.12 or later](https://img.shields.io/badge/Python_3.12+-1b7f79?logo=python&logoColor=white)](pyproject.toml)
[![MIT license](https://img.shields.io/badge/MIT_license-946120)](LICENSE)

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

Steps 1 to 4 name the shortcut, 5 and 6 locate it, and 7 removes it. The paper defines the symbols.

WεFix finds the shortcut from class and subclass names alone. **WεFix+** replaces the LLM's scenes
with unlabeled task images. Both use validation data only to choose how many components
to edit. The [project page][page] explains each step with interactive figures.

## Results

Averaged over three benchmarks and nine CLIP backbones, WεFix raises worst-group accuracy from 53.2%
to 66.7%, and WεFix+ to 68.0%. Overall accuracy also rises, from 82.3% to 85.0% and 85.6%.

Worst-group accuracy is the lowest accuracy over the groups defined by class and attribute, such as
landbirds on water. The benchmark columns show it for each benchmark, averaged over the backbones.
Bold marks the best result among the methods that are not given the bias.

| Method | Given the bias | Waterbirds | CelebA | UrbanCars | Mean worst-group | Mean overall |
|---|:---:|---:|---:|---:|---:|---:|
| CLIP (unedited) | n/a | 45.4 | 63.8 | 50.4 | 53.2 | 82.3 |
| B2T | no | 48.8 | 66.0 | 51.5 | 55.4 | 82.1 |
| DIAL+ | no | 41.4 | 58.3 | 56.7 | 52.1 | 84.0 |
| RoboShot | no | 44.0 | 61.0 | 41.8 | 48.9 | 81.2 |
| TTR | no | 51.6 | 39.9 | 52.1 | 47.9 | 77.3 |
| **WεFix** | no | **54.5** | 79.0 | 66.7 | 66.7 | 85.0 |
| **WεFix+** | no | 54.4 | **80.0** | **69.7** | **68.0** | **85.6** |
| Orth-Cali | yes | 64.8 | 78.3 | 76.7 | 73.3 | 85.2 |
| PRISM-mini | yes | 53.4 | 73.8 | 74.8 | 67.3 | 84.5 |
| TIE\* | yes | 58.5 | 74.1 | 67.4 | 66.7 | 84.5 |
| SITH | yes | 41.1 | 63.1 | 54.1 | 52.8 | 82.6 |
| TextSpan | yes | 49.2 | 56.4 | 53.9 | 53.1 | 83.6 |

Of the 27 settings, WεFix raised worst-group accuracy in 23, left it unchanged in two and lowered it in
two, by at most 1.4 points. WεFix+ raised it in 26 and lowered it in one, by 3.4 points.

We also reused the CelebA edit, unchanged, for face retrieval with two backbones and three image
pools. WεFix+ lowered the gender skew (KL@500) of the results in all six cases.

## Quick start

**1. Install.** You need a CUDA GPU and [uv](https://docs.astral.sh/uv/getting-started/installation/), which
also provides Python 3.12:

```bash
git clone https://github.com/MatteoMorellini/WeFix.git && cd WeFix
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e . --torch-backend=auto
```

The last option picks the PyTorch build that fits your GPU driver. Run it on the machine with the GPU.

**2. Get the weights.** Download `WeFix_weights.tar.gz` (402 MB) from [Google Drive][weights] into the
repository folder and unpack it:

```bash
mkdir -p artifacts && tar -xzf WeFix_weights.tar.gz -C artifacts --strip-components=1
```

**3. See the shortcut.** This reads the words that WεFix selected for the paper from the archive. It
needs no dataset, GPU or CLIP download:

```bash
wefix explain words --benchmark waterbirds --backbone ViT-L-14/laion2b_s32b_b82k
```

It writes all words to `results/waterbirds_ViT-L-14_laion2b_s32b_b82k/analysis/words.json`. The first
five for WεFix are:

| Class | Words |
|---|---|
| waterbird | swimming, flooded, drowning, flooding, sea |
| landbird | hedge, ivy, trees, tree, shrubs |

**4. Remove it.** Download CelebA, then edit and evaluate a hair-color classifier. The second command
takes about two minutes on an A100:

```bash
bash scripts/download_data.sh celeba
wefix run --benchmark celeba --backbone ViT-B-32/openai
```

The results go to `results/celeba_ViT-B-32_openai/`. In the paper, worst-group accuracy in this
setting is 67.2% for CLIP, 85.0% for WεFix and 80.6% for WεFix+.

**5. Use the edited model.** Save it as ordinary OpenCLIP weights:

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

<details>
<summary>Exact package versions and archive contents</summary>

- **Exact versions of the paper:** install with
  `uv pip install -r requirements-paper.txt -e . --torch-backend=auto`.
- **OpenCLIP:** keep it below version 4, which changed the attention layers that WεFix edits. The
  installation already does this.
- **Archive:** it holds the LoRA adapters of the fine-tuned CelebA and UrbanCars models, the LLM
  descriptions, the directions found by WεFix, the averages used by the edit and the inputs of the
  comparison methods. OpenCLIP downloads the pretrained CLIP weights.
- **Recomputing:** `wefix` skips a stage whose output is in `artifacts/` and runs it otherwise.
  [docs/REPRODUCE.md](docs/REPRODUCE.md) lists the exceptions.

</details>

## Repository layout

The three stages of the method are three packages: `naming/`, `locating/` and `removing/`.

```
WeFix/
├── src/wefix/           # the Python package behind the `wefix` command
│   ├── naming/          # stage 1: descriptions, word ranking, attribute directions
│   ├── locating/        # stage 2: component scores
│   ├── removing/        # stage 3: rank-one components, mean ablation
│   ├── clip/            # OpenCLIP and timm image encoders, LoRA adapters
│   ├── benchmarks/      # Waterbirds, CelebA, UrbanCars
│   ├── finetuning/      # LoRA fine-tuning that induces the shortcut
│   ├── evaluation/      # group metrics, budget selection
│   ├── baselines/       # the nine comparison methods
│   ├── retrieval/       # face retrieval
│   ├── studies/         # ablations and supplementary studies
│   └── analysis/        # words, component concepts, images, saliency
├── scripts/             # dataset downloads and UrbanCars generation
├── docs/                # REPRODUCE.md (every table and figure) and DATA.md (datasets)
├── expected/            # the paper's numbers, to compare with yours
├── tests/               # unit tests
├── artifacts/           # the weights archive, unpacked by you
├── data/                # datasets, downloaded by you
└── results/             # everything that `wefix` writes
```

## Use your own dataset

You can also run WεFix on a classification task that is not in the paper, with two classes of your
choice. You describe the dataset in one Python class, and the `wefix` commands then work on it.

1. **Describe the dataset.** Create a subclass of `BaseBenchmark` in `src/wefix/benchmarks/`, using
   [`_waterbirds.py`](src/wefix/benchmarks/_waterbirds.py) as a template. It gives the two class names,
   their subclasses (such as bird species) and the images with their labels. Keep `fine_tuned = False`
   to edit a pretrained CLIP.
2. **Register it.** Add its name to `BENCHMARK` in `src/wefix/_settings.py` and the class to
   `BENCHMARKS` in `src/wefix/benchmarks/__init__.py`.
3. **Download the reference data.** WεFix needs general images from CC3M and the ConceptNet word list:

   ```bash
   bash scripts/download_data.sh cc3m conceptnet
   ```

4. **Run it.** The first command asks an LLM for the class descriptions, and the second edits CLIP and
   evaluates it. Replace `NAME` with the name you registered:

   ```bash
   wefix describe --benchmark NAME
   wefix run --benchmark NAME --backbone ViT-B-32/openai
   ```

## Reproducing the paper

The paper uses three datasets. Download two of them:

```bash
bash scripts/download_data.sh waterbirds celeba
```

UrbanCars has no public copy, so you generate it with its authors' code. [docs/DATA.md](docs/DATA.md)
explains how.

Without options, `wefix run` evaluates CLIP, WεFix and WεFix+ in all 27 settings. `wefix report` averages
the settings found in `results/` and compares them with ours:

```bash
wefix run
wefix report --compare expected/classification.csv
```

[docs/REPRODUCE.md](docs/REPRODUCE.md) gives the command and running time for each table and figure. It
also lists the details that the paper abbreviates.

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
