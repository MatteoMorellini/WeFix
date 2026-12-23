"""The three classification benchmarks behind one contract.

Directory structure:
├── _base.py         # BaseBenchmark: classes, attributes, splits, subclass names
├── _images.py       # LabelledImages, ImageDataset and ImageLoader
├── _waterbirds.py   # Waterbirds, evaluated with the pretrained model
├── _celeba.py       # CelebA hair colour, fine-tuned on a correlated sample
└── _urbancars.py    # UrbanCars, fine-tuned on its correlated training split
"""

from pathlib import Path

from wefix._settings import BENCHMARK

from ._base import BaseBenchmark
from ._celeba import CelebA
from ._images import SPLIT, ImageDataset, ImageLoader, LabelledImages
from ._urbancars import UrbanCars
from ._waterbirds import Waterbirds

BENCHMARKS: dict[BENCHMARK, type[BaseBenchmark]] = {
    benchmark.name: benchmark for benchmark in (Waterbirds, CelebA, UrbanCars)
}


def load_benchmark(name: BENCHMARK, root: Path) -> BaseBenchmark:
    """Benchmark ``name`` with its files under ``root``."""
    return BENCHMARKS[name](root)


__all__ = [
    "BENCHMARKS",
    "SPLIT",
    "BaseBenchmark",
    "CelebA",
    "ImageDataset",
    "ImageLoader",
    "LabelledImages",
    "UrbanCars",
    "Waterbirds",
    "load_benchmark",
]
