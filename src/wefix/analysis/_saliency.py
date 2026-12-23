"""Where the evidence for the true class lies in the image (Fig. 3)."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, override

import torch
import torch.nn.functional as F
from torch import Tensor

from wefix._pipeline import SCORERS, VARIANT
from wefix._settings import BENCHMARK
from wefix.benchmarks import SPLIT
from wefix.exceptions import WeFixError
from wefix.removing import Budget

from ._base import BaseAnalysis

if TYPE_CHECKING:
    from pathlib import Path

    from wefix._pipeline import SettingPipeline


class Saliency(BaseAnalysis):
    """Gradient of the true-class logit times activation, in the last block.

    Saves ``saliency.png`` with one row per image: input, unedited model, WeFix. The
    default images are those of the paper: a landbird on water and a waterbird on land
    that LAION-2B ViT-L/14 misclassifies and WeFix corrects.
    """

    name = "saliency"
    shows = "Fig. 3"
    IMAGES: ClassVar[dict[BENCHMARK, tuple[int, ...]]] = {BENCHMARK.WATERBIRDS: (3593, 16)}

    @staticmethod
    def explain(run: SettingPipeline, images: Tensor, labels: Tensor) -> tuple[Tensor, Tensor]:
        """Maps scaled to a maximum of 1, shape (images, h, w), and class similarities."""
        encoder = run.model.image_encoder
        captured: list[Tensor] = []
        handle = encoder.layers[-1].ln_1.register_forward_hook(
            lambda _module, _inputs, output: captured.append(output)
        )
        try:
            with torch.enable_grad():
                pixels = images.to(run.device).requires_grad_()
                embedding = F.normalize(encoder(pixels).float(), dim=-1)
                logits = 100 * embedding @ run.classifier.to(run.device).T
                score = logits.gather(1, labels[:, None].to(run.device)).sum()
                (gradient,) = torch.autograd.grad(score, captured)
        finally:
            handle.remove()
        maps = (captured[0].detach() * gradient)[:, 1:].sum(-1).relu()
        maps = maps / maps.amax(1, keepdim=True).clamp_min(1e-12)
        return maps.view(-1, *encoder.grid_size).cpu(), logits.detach().cpu() / 100

    @override
    def execute(self, run: SettingPipeline) -> None:
        chosen = self.IMAGES.get(run.setting.benchmark)
        if chosen is None:
            message = f"The paper shows saliency for Waterbirds only, not {run.setting}"
            raise WeFixError(message)
        dataset = run.benchmark.evaluation(SPLIT.TEST).dataset(run.model.transform)
        pairs = [dataset[i] for i in chosen]
        pixels = torch.stack([image for image, _ in pairs])
        labels = torch.tensor([label for _, label in pairs])
        scores = run.scores(run.directions(VARIANT.WEFIX), SCORERS[VARIANT.WEFIX])
        budget = run.evaluator.select(scores, run.reference.coefficients)
        maps = {"Base": self.explain(run, pixels, labels)}
        run.editor.apply(Budget.top(scores, budget), run.reference.coefficients)
        try:
            maps["WeFix"] = self.explain(run, pixels, labels)
        finally:
            run.editor.restore()
        self.draw(run, pixels, labels, maps, self.folder(run) / "saliency.png")
        self.write(
            run,
            {
                "images": list(chosen),
                "budget": budget,
                "predictions": {k: logits.argmax(1).tolist() for k, (_, logits) in maps.items()},
            },
        )

    @staticmethod
    def draw(
        run: SettingPipeline,
        pixels: Tensor,
        labels: Tensor,
        maps: dict[str, tuple[Tensor, Tensor]],
        path: Path,
    ) -> None:
        """Overlay the maps, on a square-root scale, with the predicted classes."""
        import matplotlib as mpl

        mpl.use("Agg")
        import matplotlib.pyplot as plt

        shown = pixels - pixels.amin((1, 2, 3), keepdim=True)
        shown = (shown / shown.amax((1, 2, 3), keepdim=True)).permute(0, 2, 3, 1)
        names = run.benchmark.class_names
        figure, axes = plt.subplots(len(pixels), 1 + len(maps), figsize=(6, 2.2 * len(pixels)))
        for row, image in enumerate(shown):
            axes[row][0].imshow(image)
            axes[row][0].set_title(names[int(labels[row])], fontsize=9)
            for axis, (name, (heat, logits)) in zip(axes[row][1:], maps.items(), strict=True):
                large = F.interpolate(heat[row][None, None], size=image.shape[:2], mode="bilinear")
                axis.imshow(image)
                axis.imshow(large[0, 0].sqrt(), cmap="inferno", alpha=0.6, vmin=0, vmax=1)
                axis.set_title(f"{name}: {names[int(logits[row].argmax())]}", fontsize=9)
            for axis in axes[row]:
                axis.set_axis_off()
        figure.tight_layout()
        figure.savefig(path, dpi=200)
        plt.close(figure)
