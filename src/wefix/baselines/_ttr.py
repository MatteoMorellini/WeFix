"""TTR (Lu et al., 2025): segment patches at test time and keep the queried segment."""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, replace
from enum import StrEnum, auto
from itertools import product
from typing import TYPE_CHECKING, ClassVar, cast, override

import numpy as np
import torch
import torch.nn.functional as F
from open_clip import CustomTextCLIP
from scipy.ndimage import gaussian_filter
from sklearn.cluster import KMeans
from torch import Tensor
from torch.utils.data import Subset

from wefix._settings import BENCHMARK, Backbone
from wefix.benchmarks import ImageLoader

from ._base import BaseBaseline

if TYPE_CHECKING:
    from collections.abc import Iterator

    from numpy.typing import NDArray

    from wefix.benchmarks import SPLIT, ImageDataset
    from wefix.clip import CLIPModel

    from ._base import BaselineInputs

_BATCH = 128  # larger than every queue, so the first batch fills it


class POOL(StrEnum):
    """Text token used for the query; the released notebooks differ."""

    LAST = auto()
    ARGMAX = auto()
    FIRST = auto()


class RULE(StrEnum):
    """Which segment is kept: least similar raw mean, or most similar unit mean."""

    NEGATIVE_RAW = auto()
    POSITIVE_UNIT = auto()


@dataclass(frozen=True)
class TTRSetting:
    """Settings of one run; rank, smoothing, seeds and query are fixed per benchmark."""

    query: str
    rank: int
    sigma: float
    seed: int
    kmeans_seed: int
    queue: int = 28
    clusters: int = 3
    pool: POOL = POOL.LAST
    rule: RULE = RULE.NEGATIVE_RAW

    @property
    def key(self) -> str:
        """Name of the searched part."""
        return f"q{self.queue}_k{self.clusters}_{self.pool}_{self.rule}"


# Values of the authors' notebooks.
BENCHMARK_SETTINGS: dict[BENCHMARK, TTRSetting] = {
    BENCHMARK.WATERBIRDS: TTRSetting("a photo of a bird.", 16, 0.72, 10, 10),
    BENCHMARK.CELEBA: TTRSetting("A photo of visible hair.", 3, 0.85, 2048, 0),
    BENCHMARK.URBANCARS: TTRSetting("a photo of a car.", 16, 0.75, 20, 10),
}
# (queue, clusters, pool, rule) with the best mean validation worst group per backbone.
SELECTED: dict[Backbone, tuple[int, int, POOL, RULE]] = {
    Backbone("ViT-B-32", "openai"): (50, 2, POOL.LAST, RULE.NEGATIVE_RAW),
    Backbone("ViT-B-32", "laion2b_s34b_b79k"): (50, 3, POOL.ARGMAX, RULE.NEGATIVE_RAW),
    Backbone("ViT-B-32", "datacomp_xl_s13b_b90k"): (50, 2, POOL.ARGMAX, RULE.NEGATIVE_RAW),
    Backbone("ViT-B-16", "openai"): (50, 3, POOL.ARGMAX, RULE.NEGATIVE_RAW),
    Backbone("ViT-B-16", "laion2b_s34b_b88k"): (12, 2, POOL.LAST, RULE.POSITIVE_UNIT),
    Backbone("ViT-B-16", "datacomp_xl_s13b_b90k"): (50, 3, POOL.ARGMAX, RULE.NEGATIVE_RAW),
    Backbone("ViT-L-14", "openai"): (12, 3, POOL.ARGMAX, RULE.NEGATIVE_RAW),
    Backbone("ViT-L-14", "laion2b_s32b_b82k"): (50, 3, POOL.ARGMAX, RULE.NEGATIVE_RAW),
    Backbone("ViT-L-14", "datacomp_xl_s13b_b90k"): (28, 3, POOL.ARGMAX, RULE.NEGATIVE_RAW),
    Backbone("ViT-H-14", "laion2b_s32b_b79k"): (50, 2, POOL.ARGMAX, RULE.NEGATIVE_RAW),
    Backbone("MobileCLIP2-L-14", "dfndr2b"): (28, 2, POOL.LAST, RULE.NEGATIVE_RAW),
}


class PatchTokens:
    """Token-wise image embeddings and text queries with an explicit pooling."""

    @staticmethod
    @torch.no_grad()
    def images(model: CLIPModel, pixels: Tensor) -> Tensor:
        """Projected CLS and patch tokens."""
        encoder = model.image_encoder
        tokens = encoder.transformer(encoder.embed(pixels))
        return encoder.proj(encoder.ln_post(tokens))

    @staticmethod
    @torch.no_grad()
    def query(model: CLIPModel, prompt: str, pool: POOL) -> Tensor:
        """Raw text embedding read from the token ``pool``."""
        native = model.native
        owner, name = (
            (native.text, "pool_type")
            if isinstance(native, CustomTextCLIP)
            else (native, "text_pool_type")
        )
        previous = getattr(owner, name)
        setattr(owner, name, pool.value)
        try:
            return model.encode_texts([prompt], unit=False)
        finally:
            setattr(owner, name, previous)


class PatchSegmenter:
    """Clusters the patches of a queue of images and picks one cluster."""

    COMPONENTS: ClassVar[int] = 3

    def __init__(self, setting: TTRSetting, query: Tensor) -> None:
        """Bind the setting and the unit text query."""
        self.setting = setting
        self.query = F.normalize(query, dim=1)

    def scores(self, patches: Tensor, labels: Tensor) -> Tensor:
        """Similarity of every cluster mean with the query, as released.

        Clusters without patches keep the notebooks' placeholder values.
        """
        means = torch.vstack(
            [patches[labels == i].mean(dim=0, keepdim=True) for i in range(self.setting.clusters)]
        )
        if self.setting.rule is RULE.NEGATIVE_RAW:
            return (-torch.nan_to_num(means, nan=10) @ self.query.T).squeeze(1)
        missing = means.isnan()
        if missing.any():
            means = torch.where(missing, means[~missing].max(), means)
        return (F.normalize(means, dim=1) @ self.query.T).squeeze(1)

    @torch.no_grad()
    def keep(self, history: Tensor, patches: Tensor, position: int) -> Tensor:
        """Mask of the kept patches of the image at ``position`` in the queue."""
        history = history.to(patches.device)
        _, _, vectors = torch.svd_lowrank(history, q=self.setting.rank)
        reduced = (history @ vectors[:, : self.COMPONENTS]).cpu().numpy()
        smoothed = gaussian_filter(reduced, sigma=(self.setting.sigma, 0))
        clusters = KMeans(
            n_clusters=self.setting.clusters, random_state=self.setting.kmeans_seed, n_init="auto"
        )
        assigned = cast("NDArray[np.int64]", clusters.fit_predict(smoothed))
        count = len(patches)
        labels = torch.from_numpy(assigned[position * count : (position + 1) * count].copy()).long()
        chosen = self.scores(patches, labels.to(patches.device)).softmax(dim=0).argmax()
        return labels == int(chosen)


class TTR(BaseBaseline):
    """Masks each test image to one segment and classifies it again.

    Images arrive as a stream in a fixed random order. The default uses the setting
    selected per backbone in the paper; ``search=True`` repeats the 36-point search.
    """

    name = "ttr"
    needs_attribute = False
    tuned = True
    QUEUES: ClassVar[tuple[int, ...]] = (12, 28, 50)
    CLUSTERS: ClassVar[tuple[int, ...]] = (2, 3)

    def __init__(self, *, search: bool = False) -> None:
        """Choose between the paper's settings and the full search."""
        self.search = search

    def settings(self, inputs: BaselineInputs) -> Iterator[TTRSetting]:
        """Settings to evaluate, in the order that breaks ties."""
        base = BENCHMARK_SETTINGS[inputs.benchmark.name]
        backbone = inputs.run.setting.backbone
        if self.search or backbone not in SELECTED:
            choices = product(
                self.QUEUES,
                self.CLUSTERS,
                (POOL.LAST, POOL.ARGMAX, POOL.FIRST),
                (RULE.NEGATIVE_RAW, RULE.POSITIVE_UNIT),
            )
        else:
            choices = iter((SELECTED[backbone],))
        for queue, clusters, pool, rule in choices:
            yield replace(base, queue=queue, clusters=clusters, pool=pool, rule=rule)

    @staticmethod
    def seed(seed: int) -> None:
        """The notebooks' seeding."""
        random.seed(seed)
        np.random.seed(seed)  # noqa: NPY002 -- as in the released code
        torch.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    @staticmethod
    @torch.no_grad()
    def stream(
        model: CLIPModel, dataset: ImageDataset, setting: TTRSetting, workers: int = 8
    ) -> Tensor:
        """Unit embeddings of the masked images, in the dataset's order.

        The queue starts with the first ``queue + 1`` images of the stream, as in the
        released code, and then drops the oldest image at every step.
        """
        TTR.seed(setting.seed)
        order = torch.randperm(
            len(dataset), generator=torch.Generator().manual_seed(setting.seed)
        ).tolist()
        segmenter = PatchSegmenter(setting, PatchTokens.query(model, setting.query, setting.pool))
        queue: deque[Tensor] = deque()
        rows: list[Tensor] = []
        step = 0
        for pixels, _ in ImageLoader.make(Subset(dataset, order), _BATCH, workers):
            tokens = PatchTokens.images(model, pixels.to(model.device)).float()[:, 1:].cpu()
            queue.extend(tokens[: setting.queue + 1] if step == 0 else ())
            side = int(tokens.shape[1] ** 0.5)
            masks = []
            for current in tokens:
                position = step
                if step >= setting.queue:
                    queue.popleft()
                    queue.append(current)
                    position = len(queue) - 1
                kept = segmenter.keep(torch.vstack(list(queue)), current.to(model.device), position)
                masks.append(kept.view(1, side, side).float())
                step += 1
            mask = F.interpolate(torch.stack(masks), size=pixels.shape[-2:], mode="nearest")
            encoded = PatchTokens.images(model, (pixels * mask).to(model.device))[:, 0].float()
            rows.append(F.normalize(encoded, dim=-1).cpu())
        features = torch.cat(rows)
        return features[torch.tensor(order).argsort()]

    @override
    def logits(self, inputs: BaselineInputs, split: SPLIT) -> dict[str, Tensor]:
        model, workers = inputs.run.model, inputs.run.workers
        dataset = inputs.images(split).dataset(model.transform)
        return {
            setting.key: self.stream(model, dataset, setting, workers) @ inputs.classifier.T
            for setting in self.settings(inputs)
        }
