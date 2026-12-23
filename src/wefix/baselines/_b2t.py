"""B2T (Kim et al., 2024): add discovered bias keywords to the class prompts."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, override

import torch
import torch.nn.functional as F
from torch import Tensor

from wefix import templates
from wefix.exceptions import MissingArtifactError

from ._base import BaseBaseline

if TYPE_CHECKING:
    from wefix.benchmarks import SPLIT

    from ._base import BaselineInputs


class B2T(BaseBaseline):
    """Prompts ``{class}`` and ``{class} {keyword}`` averaged over 80 templates.

    The keywords come from captions of misclassified validation images. The bundle holds
    those we discovered for each of the 16 searched settings (two captioners, two CLIP
    scorers, two score thresholds, with and without the class-word filter); rerun the
    authors' code (github.com/alinlab/b2t) to discover them again.
    """

    name = "b2t"
    needs_attribute = False
    tuned = True

    @classmethod
    def keywords(cls, inputs: BaselineInputs) -> dict[str, list[str]]:
        """Discovered keywords of every setting."""
        path = inputs.run.workspace.baseline(cls.name, f"{inputs.run.setting.slug}.json")
        if not path.exists():
            message = f"{path} is not in the weights bundle"
            raise MissingArtifactError(message)
        return json.loads(path.read_text(encoding="utf-8"))

    @override
    def logits(self, inputs: BaselineInputs, split: SPLIT) -> dict[str, Tensor]:
        keywords = self.keywords(inputs)
        vocabulary = ["", *sorted({word for words in keywords.values() for word in words})]
        embedded = {
            (name, word): inputs.texts(
                [t.format(f"{name} {word}".strip()) for t in templates.IMAGENET]
            )
            for name in inputs.benchmark.class_names
            for word in vocabulary
        }
        images = inputs.unit(split)
        result: dict[str, Tensor] = {}
        for setting, words in keywords.items():
            classifier = torch.stack(
                [
                    F.normalize(torch.cat([embedded[name, w] for w in ("", *words)]).mean(0), dim=0)
                    for name in inputs.benchmark.class_names
                ]
            )
            result[setting] = images @ classifier.T
        return result
