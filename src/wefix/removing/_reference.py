"""Reference constants measured on general-purpose images (CC3M)."""

from __future__ import annotations

import io
import tarfile
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Self, override

import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor, nn
from torch.utils.data import Dataset

from wefix.benchmarks import ImageLoader
from wefix.exceptions import DatasetNotFoundError, MissingArtifactError

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from ._components import ComponentEditor

REFERENCE_COUNT = 10_000


class ReferenceImages(Dataset[tuple[Tensor, int]]):
    """The first 10,000 JPEGs of ``pixparse/cc3m-wds`` (two shards), in key order."""

    def __init__(
        self, folder: Path, transform: Callable[[Any], Tensor], count: int = REFERENCE_COUNT
    ) -> None:
        """Index the shards' members; images are read by seeking into the archives."""
        self.transform = transform
        self.members: list[tuple[Path, int, int]] = []
        for path in sorted(folder.glob("cc3m-train-*.tar")):
            with tarfile.open(path) as archive:
                images = [m for m in archive.getmembers() if m.name.endswith(".jpg")]
            images.sort(key=lambda member: member.name)
            self.members += [(path, m.offset_data, m.size) for m in images]
            if len(self.members) >= count:
                break
        if len(self.members) < count:
            message = f"{folder} holds {len(self.members)} of {count} images; see docs/DATA.md"
            raise DatasetNotFoundError(message)
        self.members = self.members[:count]

    def __len__(self) -> int:
        """Number of images."""
        return len(self.members)

    @override
    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        """Transformed image and its position."""
        path, offset, size = self.members[index]
        with path.open("rb") as handle:
            handle.seek(offset)
            image = Image.open(io.BytesIO(handle.read(size))).convert("RGB")
        return self.transform(image), index


@dataclass(frozen=True)
class ReferenceConstants:
    """Mean unit image embedding and mean coefficient of every component.

    ``coefficients`` includes the singular value and the head's output bias, so that
    a component replaced by it writes what it writes on the average image.
    """

    image_mean: Tensor
    coefficients: Tensor

    @classmethod
    @torch.inference_mode()
    def measure(
        cls,
        editor: ComponentEditor,
        images: Dataset[tuple[Tensor, int]],
        device: str,
        batch_size: int = 128,
        workers: int = 8,
    ) -> Self:
        """One pass of the unedited model, recording what each head reads at CLS."""
        editor.restore()
        sums = torch.zeros(
            len(editor.attentions),
            editor.attentions[0].num_heads,
            editor.attentions[0].embed_dim,
            dtype=torch.float64,
            device=device,
        )

        def record(index: int) -> Callable[[nn.Module, tuple[Tensor, ...]], None]:
            def hook(_: nn.Module, args: tuple[Tensor, ...]) -> None:
                sums[index] += editor.attentions[index].cls_inputs(args[0]).double().sum(0)

            return hook

        handles = [
            attention.register_forward_pre_hook(record(i))
            for i, attention in enumerate(editor.attentions)
        ]
        total = torch.zeros(editor.encoder.output_dim, dtype=torch.float64, device=device)
        count = 0
        try:
            for batch, _ in ImageLoader.make(images, batch_size, workers):
                raw = editor.encoder(batch.to(device)).float()
                total += F.normalize(raw, dim=-1).double().sum(0)
                count += len(batch)
        finally:
            for handle in handles:
                handle.remove()
        matrices = torch.stack([a.get_vo() for a in editor.attentions]).float()
        outputs = torch.einsum("lhe,lhed->lhd", (sums / count).float(), matrices)
        outputs += editor.biases()
        coefficients = torch.einsum("lhd,lhcd->lhc", outputs, editor.components.write)
        return cls((total / count).float().cpu(), coefficients.cpu())

    def save(self, path: Path) -> None:
        """Write the constants."""
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"image_mean": self.image_mean, "coefficients": self.coefficients}, path)

    @classmethod
    def load(cls, path: Path) -> Self:
        """Read constants written by ``save``."""
        if not path.exists():
            message = f"{path} not found: download the bundle or run `wefix run`"
            raise MissingArtifactError(message)
        data = torch.load(path, map_location="cpu", weights_only=True)
        return cls(data["image_mean"], data["coefficients"])
