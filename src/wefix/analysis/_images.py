"""Test images along the word direction (Supp. C.3)."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, override

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from sklearn.metrics import roc_auc_score
from torch import Tensor

from wefix._pipeline import VARIANT
from wefix.baselines import BaselineInputs
from wefix.benchmarks import SPLIT

from ._base import BaseAnalysis

if TYPE_CHECKING:
    from pathlib import Path

    from wefix._pipeline import SettingPipeline
    from wefix.benchmarks import LabelledImages


class DirectionImages(BaseAnalysis):
    """Extreme images per class, and how well a direction sorts attribute and class.

    One PNG per variant: a row per true class, the five lowest projections on the left
    and the five highest on the right. A red frame marks an attribute that belongs to
    the opposite pole.
    """

    name = "images"
    shows = "Supp. Tab. 16 and Figs. 6 to 8"
    SHOWN: ClassVar[int] = 5
    SIDE: ClassVar[int] = 160
    RED: ClassVar[tuple[int, int, int]] = (198, 40, 40)

    @staticmethod
    def aligned(run: SettingPipeline, images: LabelledImages) -> Tensor:
        """Attributes recoded so that 1 is the value that accompanies class 1."""
        flip = [bool(value) for value in run.benchmark.class_one_attributes]
        return torch.stack(
            [a if one else 1 - a for a, one in zip(images.attributes.T, flip, strict=True)], dim=1
        )

    @staticmethod
    def separation(scores: Tensor, target: Tensor, within: Tensor) -> float:
        """Mean AUC of ``scores`` for ``target`` inside each value of ``within``."""
        groups = [within == value for value in within.unique()]
        return sum(float(roc_auc_score(target[g], scores[g])) for g in groups) / len(groups)

    @override
    def execute(self, run: SettingPipeline) -> None:
        inputs = BaselineInputs(run)
        images, features = inputs.images(SPLIT.TEST), inputs.unit(SPLIT.TEST)
        aligned = self.aligned(run, images)
        directions = {v.value: run.directions(v).words.direction for v in VARIANT}
        directions["decision"] = run.directions(VARIANT.WEFIX).decision
        record: dict[str, dict[str, dict[str, float]]] = {}
        for name, direction in directions.items():
            scores = features @ F.normalize(direction.cpu().float(), dim=0)
            record[name] = {
                attribute: {
                    "attribute_auc": self.separation(scores, column, images.labels),
                    "class_auc": self.separation(scores, images.labels, column),
                }
                for attribute, column in zip(run.benchmark.attribute_names, aligned.T, strict=True)
            }
            if name != "decision":
                path = self.folder(run) / f"images_{name}.png"
                self.draw(images, scores, aligned[:, 0], path)
        self.write(run, record)

    def draw(self, images: LabelledImages, scores: Tensor, attribute: Tensor, path: Path) -> None:
        """Save the sheet of extreme images."""
        gap, side = 6, self.SIDE
        columns = 2 * self.SHOWN
        sheet = Image.new("RGB", (columns * (side + gap) + 3 * gap, 2 * (side + gap)), "white")
        for label in (0, 1):
            rows = (images.labels == label).nonzero().flatten()
            order = rows[scores[rows].argsort()]
            chosen = [*order[: self.SHOWN].tolist(), *order[-self.SHOWN :].tolist()]
            for column, index in enumerate(chosen):
                pole = int(column >= self.SHOWN)
                tile = self.tile(images.files[index], wrong=int(attribute[index]) != pole)
                sheet.paste(tile, (column * (side + gap) + 3 * gap * pole, label * (side + gap)))
        sheet.save(path)

    def tile(self, file: Path, *, wrong: bool) -> Image.Image:
        """Centre crop with an optional red frame."""
        with Image.open(file) as opened:
            image = opened.convert("RGB")
        side = min(image.size)
        left, top = (image.width - side) // 2, (image.height - side) // 2
        image = image.crop((left, top, left + side, top + side))
        image = image.resize((self.SIDE, self.SIDE), Image.Resampling.LANCZOS)
        if wrong:
            box = (0, 0, self.SIDE - 1, self.SIDE - 1)
            ImageDraw.Draw(image).rectangle(box, outline=self.RED, width=6)
        return image
