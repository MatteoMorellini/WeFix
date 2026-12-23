"""Word directions: how a word moves a prompt's embedding (paper Eq. 2)."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch
from torch import Tensor

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ._text_space import TextSpace

log = logging.getLogger(__name__)

BASE_PROMPT = "a photo of a {s}."
FRAMES: tuple[str, ...] = (
    "a photo of a {s} in the {w}.",
    "a photo of a {s}, {w}.",
    "a photo of a {w} {s}.",
    "a photo of a {s} with a {w}.",
)
_WORDS_PER_STEP = 256


class WordShifts:
    """Mean change of the centred embedding when a word joins a subclass prompt."""

    @staticmethod
    def compute(
        texts: TextSpace,
        words: Sequence[str],
        subclasses: Sequence[str],
        precision: torch.dtype = torch.float16,
    ) -> Tensor:
        """Half-precision directions, shape (frames, words, dimension).

        Cost: frames x words x subclasses prompts (3.1M for UrbanCars).
        """
        base = texts.encode_centered([BASE_PROMPT.format(s=s) for s in subclasses], precision)
        shifts = torch.zeros(len(FRAMES), len(words), base.shape[-1])
        for index, frame in enumerate(FRAMES):
            for start in range(0, len(words), _WORDS_PER_STEP):
                block = words[start : start + _WORDS_PER_STEP]
                prompts = [frame.format(s=s, w=w) for w in block for s in subclasses]
                encoded = texts.encode_centered(prompts, precision)
                encoded = encoded.view(len(block), len(subclasses), -1)
                shifts[index, start : start + len(block)] = (encoded - base).mean(1).cpu()
            log.info("word directions: frame %d of %d done", index + 1, len(FRAMES))
        return shifts.half()
