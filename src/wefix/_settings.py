"""Backbones, benchmarks and the 27 evaluation settings of the paper."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum, auto
from typing import Self


class BENCHMARK(StrEnum):
    """The three classification benchmarks of the paper."""

    WATERBIRDS = auto()
    CELEBA = auto()
    URBANCARS = auto()


@dataclass(frozen=True)
class Backbone:
    """One OpenCLIP checkpoint: architecture and pretraining tag."""

    architecture: str
    pretraining: str

    @property
    def quick_gelu(self) -> bool:
        """OpenAI's weights were trained with QuickGELU; the others were not."""
        return self.pretraining == "openai"

    @property
    def slug(self) -> str:
        """File-system name, e.g. ``ViT-B-32_openai``."""
        return f"{self.architecture}_{self.pretraining}"

    @classmethod
    def parse(cls, text: str) -> Self:
        """Read ``ViT-B-32/openai``."""
        architecture, _, pretraining = text.partition("/")
        if not architecture or not pretraining:
            message = f"Expected ARCHITECTURE/PRETRAINING, got {text!r}"
            raise ValueError(message)
        return cls(architecture, pretraining)

    def __str__(self) -> str:
        """Command-line form, the inverse of ``parse``."""
        return f"{self.architecture}/{self.pretraining}"


@dataclass(frozen=True)
class Setting:
    """One benchmark evaluated on one backbone."""

    benchmark: BENCHMARK
    backbone: Backbone

    @property
    def slug(self) -> str:
        """Name of the setting's run folder."""
        return f"{self.benchmark.value}_{self.backbone.slug}"

    def __str__(self) -> str:
        """Human-readable name for logs."""
        return f"{self.benchmark.value} {self.backbone}"


# The nine backbones of Tab. 1: three architectures x three pretraining sources.
MAIN_BACKBONES: tuple[Backbone, ...] = (
    Backbone("ViT-B-32", "openai"),
    Backbone("ViT-B-32", "laion2b_s34b_b79k"),
    Backbone("ViT-B-32", "datacomp_xl_s13b_b90k"),
    Backbone("ViT-B-16", "openai"),
    Backbone("ViT-B-16", "laion2b_s34b_b88k"),
    Backbone("ViT-B-16", "datacomp_xl_s13b_b90k"),
    Backbone("ViT-L-14", "openai"),
    Backbone("ViT-L-14", "laion2b_s32b_b82k"),
    Backbone("ViT-L-14", "datacomp_xl_s13b_b90k"),
)
# The two further architectures of Supp. Tab. 10.
EXTRA_BACKBONES: tuple[Backbone, ...] = (
    Backbone("ViT-H-14", "laion2b_s32b_b79k"),
    Backbone("MobileCLIP2-L-14", "dfndr2b"),
)
MAIN_SETTINGS: tuple[Setting, ...] = tuple(
    Setting(benchmark, backbone) for benchmark in BENCHMARK for backbone in MAIN_BACKBONES
)
