"""WeFix: name, locate and remove spurious attributes in CLIP's weights.

Directory structure:
├── _settings.py   # Backbones, benchmarks and the 27 settings of the paper
├── _paths.py      # Workspace: datasets, artifacts (weights bundle), results
├── _pipeline.py   # SettingPipeline: the three stages and their evaluation
├── _cli.py        # Command line; one class per command
├── _report.py     # Result tables and their comparison with the paper
├── templates.py   # Prompt ensembles of the CLIP release
├── exceptions.py  # Exception hierarchy
├── clip/          # Models, LoRA adapters, editable attention
├── benchmarks/    # Waterbirds, CelebA, UrbanCars
├── finetuning/    # LoRA fine-tuning on spuriously correlated data
├── naming/        # Stage 1: words and attribute directions
├── locating/      # Stage 2: component scores
├── removing/      # Stage 3: mean ablation and reference constants
├── evaluation/    # Group metrics and the validation/test protocol
├── baselines/     # The nine comparison methods
├── retrieval/     # Face retrieval (Tab. 2)
├── studies/       # Ablations and supplementary studies
├── analysis/      # Words, component concepts, images, saliency
└── assets/        # Vocabulary and RoboShot insights
"""

from ._paths import Workspace
from ._pipeline import SCORERS, VARIANT, SettingPipeline
from ._settings import (
    BENCHMARK,
    EXTRA_BACKBONES,
    MAIN_BACKBONES,
    MAIN_SETTINGS,
    Backbone,
    Setting,
)

__all__ = [
    "BENCHMARK",
    "EXTRA_BACKBONES",
    "MAIN_BACKBONES",
    "MAIN_SETTINGS",
    "SCORERS",
    "VARIANT",
    "Backbone",
    "Setting",
    "SettingPipeline",
    "Workspace",
]
