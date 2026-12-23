"""LoRA fine-tuning of both CLIP encoders on spuriously correlated images."""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from wefix import templates
from wefix.clip import ALPHA, RANK, BaseLoRAAdapter, CLIPModel
from wefix.exceptions import TrainingError

if TYPE_CHECKING:
    from pathlib import Path

    from torch import Tensor, nn

    from wefix._settings import Backbone
    from wefix.benchmarks import BaseBenchmark
    from wefix.clip import NativeCLIP

log = logging.getLogger(__name__)

_OVERFLOW_RETRIES = 12


@dataclass(frozen=True)
class FineTuningConfig:
    """Recipe shared by every backbone (Supp. A.2)."""

    rank: int = RANK
    alpha: float = ALPHA
    epochs: int = 10
    batch_size: int = 32
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    workers: int = 8
    seed: int = 0


class BiasedFineTuner:
    """Trains the adapters that make a pretrained model rely on the shortcut.

    The loss is the cross-entropy of the zero-shot classifier. Each batch uses one
    random ImageNet prompt, re-encoded by the adapted text encoder; the logit scale
    is frozen and the last epoch is kept.
    """

    def __init__(self, config: FineTuningConfig, device: str = "cuda") -> None:
        """Bind the recipe."""
        self.config, self.device = config, device

    def _step(
        self,
        model: NativeCLIP,
        batch: tuple[Tensor, Tensor, Tensor],
        optimizer: torch.optim.Optimizer,
        scaler: torch.GradScaler,
        parameters: list[nn.Parameter],
    ) -> float:
        """One update; a batch that overflows in fp16 is retried at a lower scale."""
        images, labels, tokens = (x.to(self.device) for x in batch)
        for _ in range(_OVERFLOW_RETRIES):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                image = F.normalize(model.encode_image(images).float(), dim=-1)
                text = F.normalize(model.encode_text(tokens).float(), dim=-1)
                logits = model.logit_scale.exp().detach() * image @ text.T
                loss = F.cross_entropy(logits, labels)
            if not bool(torch.isfinite(loss)):
                break
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            finite = all(
                bool(torch.isfinite(p.grad).all()) for p in parameters if p.grad is not None
            )
            if finite:
                torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            scaler.step(optimizer)  # skipped by the scaler when not finite
            scaler.update()
            if finite:
                return float(loss.detach())
        message = "Training diverged: nonfinite loss or gradients"
        raise TrainingError(message)

    def train(self, backbone: Backbone, benchmark: BaseBenchmark, output: Path) -> None:
        """Fine-tune ``backbone`` on the benchmark's training images; save the adapter."""
        config = self.config
        torch.manual_seed(config.seed)
        torch.set_float32_matmul_precision("highest")
        model, transform, tokenizer = CLIPModel.native_model(backbone, self.device)
        adapter = BaseLoRAAdapter.make(model)
        parameters = adapter.install(config.rank, config.alpha)
        # Training images get the evaluation transform: no augmentation.
        loader = DataLoader(
            benchmark.training().dataset(transform),
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=config.workers,
            generator=torch.Generator().manual_seed(config.seed),
            pin_memory=True,
            persistent_workers=config.workers > 0,
        )
        optimizer = torch.optim.AdamW(
            parameters, lr=config.learning_rate, weight_decay=config.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config.epochs * len(loader)
        )
        scaler = torch.GradScaler("cuda", init_scale=128.0)
        names = benchmark.class_names
        prompts = [tokenizer([t.format(n) for n in names]) for t in templates.IMAGENET]
        rng = random.Random(config.seed)
        for epoch in range(1, config.epochs + 1):
            model.train()
            total, count = 0.0, 0
            for images, labels in loader:
                batch = (images, labels, prompts[rng.randrange(len(prompts))])
                loss = self._step(model, batch, optimizer, scaler, parameters)
                scheduler.step()
                total, count = total + loss * len(labels), count + len(labels)
            log.info("%s: epoch %d/%d, loss %.5f", backbone, epoch, config.epochs, total / count)
        output.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"lora": adapter.state_dict(), "epoch": config.epochs}, output)
