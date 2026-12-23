"""Spuriousness scores of the components (paper Sec. 3.3)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum, auto
from typing import TYPE_CHECKING, override

import torch
import torch.nn.functional as F
from torch import Tensor

if TYPE_CHECKING:
    from wefix.clip import ImageEncoder
    from wefix.naming import Directions, SemanticAtoms
    from wefix.removing import Components


class ComponentMap:
    """Maps residual-stream directions into CLIP's embedding space.

    The map applies the final LayerNorm (centring and gains, without its per-image
    scale) and the visual projection.
    """

    def __init__(self, encoder: ImageEncoder, image_mean: Tensor) -> None:
        """Read the output map of ``encoder``; ``image_mean`` is mu_ref."""
        self.gains = encoder.ln_post.weight.detach().float()
        self.projection = encoder.proj.weight.detach().float()
        self.image_mean = image_mean.to(self.projection)

    def project(self, x: Tensor) -> Tensor:
        """Image of residual directions (rows) in the embedding space."""
        return ((x - x.mean(-1, keepdim=True)) * self.gains) @ self.projection.T

    def alignment(self, x: Tensor, direction: Tensor) -> Tensor:
        """|cosine| with ``direction`` after removing the mean image, sign-averaged.

        A singular vector's sign is arbitrary, so both signs are centred on the mean
        image and averaged. For components nearly orthogonal to mu_ref this equals, up
        to one constant factor, ``max(|cos(P x, d)|, |mu_ref . d|)``, the form given in
        the paper (Eqs. 11 and 12); the paper's numbers use the expression below.
        """
        unit = F.normalize(self.project(x), dim=-1)
        direction = F.normalize(direction.to(unit), dim=0)
        signed = [
            (F.normalize(sign * unit - self.image_mean, dim=-1) @ direction).abs()
            for sign in (1, -1)
        ]
        return torch.stack(signed).mean(0)


class SemanticGate:
    """Softmax mass that a direction puts on the attribute atoms (paper Eq. 13)."""

    TEMPERATURE = 100.0

    @staticmethod
    def mass(unit: Tensor, atoms: SemanticAtoms, temperature: float = TEMPERATURE) -> Tensor:
        """Mass on ``atoms.attribute`` against ``atoms.klass`` for unit rows."""
        bank = torch.cat([atoms.attribute, atoms.klass]).to(unit)
        weights = (temperature * (unit @ bank.T).abs()).softmax(-1)
        return weights[..., : len(atoms.attribute)].sum(-1)


class BaseScorer(ABC):
    """Scores every component; the edit removes the highest scores first."""

    @abstractmethod
    def score(
        self, components: Components, mapping: ComponentMap, directions: Directions
    ) -> Tensor:
        """Nonnegative scores, shape (layer, head, component)."""


class TERM(StrEnum):
    """Factors of the WeFix score (paper Eq. 14)."""

    GAIN = auto()
    READ_ALIGNMENT = auto()
    WRITE_ALIGNMENT = auto()
    READ_GATE = auto()
    WRITE_GATE = auto()


@dataclass(frozen=True)
class WeFixScorer(BaseScorer):
    """gain x read alignment x read gate x write alignment x write gate.

    Args:
        dropped: Factors replaced by one (Tab. 3).
        read_temperature: Temperature of the read gate.
        write_temperature: Temperature of the write gate.
        use_word_direction: Read along d_attr instead of d_spur (Tab. 3).
    """

    dropped: frozenset[TERM] = frozenset()
    read_temperature: float = SemanticGate.TEMPERATURE
    write_temperature: float = SemanticGate.TEMPERATURE
    use_word_direction: bool = False

    def read_gate(self, unit_read: Tensor, directions: Directions) -> Tensor:
        """Whether the component reads the attribute rather than the class."""
        return SemanticGate.mass(unit_read, directions.atoms, self.read_temperature)

    def write_gate(self, unit_write: Tensor, directions: Directions) -> Tensor:
        """Whether the component writes the attribute rather than the class."""
        return SemanticGate.mass(unit_write, directions.atoms, self.write_temperature)

    @override
    def score(
        self, components: Components, mapping: ComponentMap, directions: Directions
    ) -> Tensor:
        read = mapping.project(components.read)
        write = mapping.project(components.write)
        unit_read, unit_write = F.normalize(read, dim=-1), F.normalize(write, dim=-1)
        spurious = directions.words.direction if self.use_word_direction else directions.spurious
        factors = {
            TERM.GAIN: components.values * write.norm(dim=-1),
            TERM.READ_ALIGNMENT: mapping.alignment(components.read, spurious),
            TERM.WRITE_ALIGNMENT: mapping.alignment(components.write, directions.decision),
            TERM.READ_GATE: self.read_gate(unit_read, directions),
            TERM.WRITE_GATE: self.write_gate(unit_write, directions),
        }
        score = components.valid.to(components.values)
        for term, factor in factors.items():
            if term not in self.dropped:
                score = score * factor
        return score


@dataclass(frozen=True)
class WeFixPlusScorer(WeFixScorer):
    """WeFix with image-based directions in the read gate (Supp. A.3).

    The read gate compares only the grounded attribute and class directions. The write
    gate is raised to ``write_power``: the paper's tables were computed with 2, the
    formula in the text corresponds to 1 (same average WG, 68.0).
    """

    read_temperature: float = 40.0
    write_power: int = 2

    @override
    def read_gate(self, unit_read: Tensor, directions: Directions) -> Tensor:
        attribute = (unit_read @ directions.spurious.to(unit_read)).abs()
        klass = (unit_read @ directions.klass.to(unit_read)).abs()
        return torch.sigmoid(self.read_temperature * (attribute - klass))

    @override
    def write_gate(self, unit_write: Tensor, directions: Directions) -> Tensor:
        return super().write_gate(unit_write, directions) ** self.write_power
