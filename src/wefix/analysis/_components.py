"""What the top-ranked components write, in ConceptNet concepts (Supp. C.2)."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, TypedDict, override

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import nnls
from torch import Tensor

from wefix._pipeline import SCORERS, VARIANT
from wefix.locating import ComponentMap

from ._base import BaseAnalysis

if TYPE_CHECKING:
    from wefix._pipeline import SettingPipeline

_BATCH = 4096


class DecodedComponent(TypedDict):
    """One component: position, score, and the concepts written by its two poles."""

    layer: int
    head: int
    component: int
    score: float
    poles: dict[str, list[str]]


class ConceptDecoder:
    """SITH's coherent orthogonal matching pursuit over ConceptNet.

    Each step adds the concept that best explains the residual, plus a bonus for
    resembling the concepts already chosen; coefficients stay nonnegative.
    """

    CONCEPTS: ClassVar[int] = 5
    COHERENCE: ClassVar[float] = 0.3

    def __init__(self, run: SettingPipeline) -> None:
        """Encode ConceptNet with the setting's own text encoder (about ten minutes)."""
        path = run.workspace.lexicon
        self.concepts = path.read_text(encoding="utf-8").splitlines()
        rows = torch.cat(
            [
                run.model.encode_texts(self.concepts[i : i + _BATCH])
                for i in range(0, len(self.concepts), _BATCH)
            ]
        )
        self.dictionary = F.normalize(rows - rows.mean(0), dim=-1)

    def decode(self, vector: Tensor) -> list[str]:
        """Concepts of one unit vector, largest coefficient first."""
        target = vector.to(self.dictionary)
        chosen: list[int] = []
        residual, weights = target, np.empty(0)
        for _ in range(self.CONCEPTS):
            affinity = self.dictionary @ residual
            if chosen:
                affinity += self.COHERENCE * (self.dictionary @ self.dictionary[chosen].mean(0))
                affinity[chosen] = -torch.inf
            chosen.append(int(affinity.argmax()))
            basis = self.dictionary[chosen]
            weights, _ = nnls(basis.T.double().cpu().numpy(), target.double().cpu().numpy())
            residual = target - torch.from_numpy(weights).to(basis) @ basis
        return [self.concepts[chosen[i]] for i in np.argsort(-weights) if weights[i] > 0]


class ComponentConcepts(BaseAnalysis):
    """Decodes both poles of the write direction of the top components."""

    name = "components"
    shows = "Supp. Tab. 15"
    TOP: ClassVar[int] = 20

    @override
    def execute(self, run: SettingPipeline) -> None:
        decoder = ConceptDecoder(run)
        # The paper centres the decoded vectors on the mean unlabelled task image, not on
        # the CC3M mean used by the scores.
        mapping = ComponentMap(run.model.image_encoder, run.image_contexts.embeddings.mean(0))
        low, high = run.benchmark.class_names
        record: dict[str, list[DecodedComponent]] = {}
        for variant in VARIANT:
            directions = run.directions(variant)
            scores = run.scores(directions, SCORERS[variant])
            decision = F.normalize(directions.decision, dim=0).to(run.device)
            rows: list[DecodedComponent] = []
            for flat in scores.flatten().argsort(descending=True)[: self.TOP]:
                layer, head, component = (int(i) for i in torch.unravel_index(flat, scores.shape))
                write = run.editor.components.write[layer, head, component]
                positive, negative = (
                    F.normalize(
                        F.normalize(mapping.project(sign * write), dim=-1) - mapping.image_mean,
                        dim=-1,
                    )
                    for sign in (1, -1)
                )
                if float(positive @ decision) < 0:
                    positive, negative = negative, positive
                rows.append(
                    {
                        "layer": run.editor.first + layer,
                        "head": head,
                        "component": component,
                        "score": float(scores[layer, head, component]),
                        "poles": {high: decoder.decode(positive), low: decoder.decode(negative)},
                    }
                )
            record[variant.value] = rows
        self.write(run, record)
