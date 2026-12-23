"""Class-preserving variant of mean ablation used with a shared budget (Supp. B.6)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum, auto
from typing import TYPE_CHECKING, Self

import torch
from torch import Tensor

if TYPE_CHECKING:
    from wefix.locating import ComponentMap
    from wefix.naming import Directions

    from ._components import Components


class PROTECTION(StrEnum):
    """Coefficient direction that a head keeps responding to."""

    NONE = auto()
    CLASS = auto()
    CLASS_WITHOUT_ATTRIBUTE = auto()


@dataclass(frozen=True)
class ResetRule:
    """One replacement rule.

    Args:
        protection: Which class-related response is retained.
        strength: Fraction of that response that is retained (p).
        gain: Scale of the replacement's contribution along the class decision (eta).
    """

    protection: PROTECTION = PROTECTION.NONE
    strength: float = 0.0
    gain: float = 1.0

    @staticmethod
    def menu() -> tuple[ResetRule, ...]:
        """The 42 rules searched in the paper."""
        protections = [(PROTECTION.NONE, 0.0)] + [
            (kind, strength)
            for kind in (PROTECTION.CLASS, PROTECTION.CLASS_WITHOUT_ATTRIBUTE)
            for strength in (0.5, 1.0, 1.5)
        ]
        return tuple(
            ResetRule(kind, strength, gain)
            for kind, strength in protections
            for gain in (1.0, 1.25, 1.5, 2.0, 2.5, 3.0)
        )


@dataclass(frozen=True)
class ProtectedReset:
    """Class and attribute responses of every component, in coefficient space.

    ``class_inputs`` and ``attribute_inputs`` hold what a component's coefficient
    carries when the head reads along the class decision or the attribute;
    ``class_writes`` is what its output adds to the decision.
    """

    class_inputs: Tensor
    attribute_inputs: Tensor
    class_writes: Tensor
    constants: Tensor

    @classmethod
    def build(
        cls,
        components: Components,
        mapping: ComponentMap,
        directions: Directions,
        constants: Tensor,
    ) -> Self:
        """Compute the responses from the weights and the named directions."""
        read = components.values[..., None] * mapping.project(components.read)
        write = mapping.project(components.write)
        decision = directions.decision.to(read)
        attribute = directions.words.direction.to(read)
        return cls(
            class_inputs=(read @ decision).double().cpu(),
            attribute_inputs=(read @ attribute).double().cpu(),
            class_writes=(write @ decision).double().cpu(),
            constants=constants.double().cpu(),
        )

    def _protected_direction(self, protection: PROTECTION) -> Tensor:
        """Unit coefficient direction per head, shape (layer, head, component)."""
        direction = self.class_inputs
        if protection is PROTECTION.CLASS_WITHOUT_ATTRIBUTE:
            v = self.attribute_inputs
            along = (v * direction).sum(-1, keepdim=True) / v.square().sum(-1, keepdim=True)
            direction = direction - v * along
        return direction / direction.norm(dim=-1, keepdim=True)

    def edit(self, mask: Tensor, rule: ResetRule) -> tuple[Tensor, Tensor]:
        """Mixing matrices and constants for ``ComponentEditor.apply_affine``."""
        mixing = torch.diag_embed(mask.double().cpu())
        if rule.protection is not PROTECTION.NONE:
            kept = self._protected_direction(rule.protection)
            identity = torch.eye(mask.shape[-1], dtype=torch.float64)
            retained = kept.unsqueeze(-1) * kept.unsqueeze(-2)
            mixing = mixing @ (identity - rule.strength * retained)
        # Smallest change of the constants that scales each layer's contribution to
        # the class decision by the gain.
        effect = torch.einsum("lhc,lhcd->lhd", self.class_writes, mixing)
        energy = effect.square().sum((-2, -1))
        current = (effect * self.constants).sum((-2, -1))
        factor = torch.where(energy > 0, (rule.gain - 1) * current / energy.clamp_min(1e-300), 0.0)
        return mixing.float(), (self.constants + factor[:, None, None] * effect).float()
