"""LLM descriptions of scenes in which each class appears (paper Sec. 3.2)."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Self

from wefix.exceptions import GenerationError, MissingArtifactError

from ._prompts import PROMPT

if TYPE_CHECKING:
    from pathlib import Path

    from wefix.benchmarks import BaseBenchmark

log = logging.getLogger(__name__)

_NUMBERED = re.compile(r"^\s*\d+\s*[.):-]\s*(.+?)\s*$")
_QUOTES = "\"'“”‘’"
_MIN_WORDS = 3
_SEED_STRIDE = 1_000_003


def numbered(completion: str) -> list[str]:
    """Texts of the numbered lines of a completion, surrounding quotes removed."""
    matches = (_NUMBERED.match(line) for line in completion.splitlines())
    return [match.group(1).strip(_QUOTES).strip() for match in matches if match]


def word_key(text: str) -> str:
    """Lowercase words of a text; texts with equal keys are duplicates."""
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


@dataclass(frozen=True)
class GenerationConfig:
    """Language model and decoding settings of the paper."""

    model: str = "Qwen/Qwen3-8B"
    revision: str | None = "b968826d9c46dd6066d109eabc6255188de91218"
    prompt: PROMPT = PROMPT.SCENE
    count: int = 1000
    per_call: int = 10
    batch_size: int = 64
    max_calls: int = 1000
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    max_new_tokens: int = 640
    seed: int = 0


@dataclass(frozen=True)
class Descriptions:
    """Unique descriptions per class, in the order in which they were generated."""

    class_names: tuple[str, ...]
    texts: tuple[tuple[str, ...], ...]

    @classmethod
    def load(cls, path: Path) -> Self:
        """Read a description file."""
        if not path.exists():
            message = f"{path} not found: run `wefix describe` or download the bundle"
            raise MissingArtifactError(message)
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(tuple(data["class_names"]), tuple(map(tuple, data["descriptions"])))

    @classmethod
    def from_subclasses(cls, benchmark: BaseBenchmark) -> Self:
        """Subclass prompts instead of LLM text (Supp. Tab. 13, "no LLM")."""
        texts: tuple[list[str], ...] = ([], [])
        labels = benchmark.subclass_labels()
        for name, label in zip(benchmark.subclasses(), labels, strict=True):
            texts[label].extend(t.format(name) for t in benchmark.subclass_templates)
        return cls(benchmark.class_names, tuple(map(tuple, texts)))

    def save(self, path: Path, config: GenerationConfig) -> None:
        """Write the descriptions with the settings that produced them."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "class_names": self.class_names,
            "generation": asdict(config),
            "descriptions": self.texts,
        }
        path.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")


class ChatModel:
    """A chat language model sampled in seeded batches."""

    def __init__(self, config: GenerationConfig) -> None:
        """Load the tokenizer and the model in half precision on the GPU."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.config = config
        self.tokenizer: Any = AutoTokenizer.from_pretrained(
            config.model, revision=config.revision, padding_side="left"
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        model: Any = AutoModelForCausalLM.from_pretrained(
            config.model, revision=config.revision, dtype=torch.bfloat16
        )
        self.model: Any = model.to("cuda")

    def complete(self, prompt: str, call: int) -> list[str]:
        """One seeded batch of sampled completions, without the thinking mode."""
        import torch

        config = self.config
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        batch = self.tokenizer([text] * config.batch_size, padding=True, return_tensors="pt")
        batch = batch.to("cuda")
        torch.manual_seed(config.seed * _SEED_STRIDE + call)
        with torch.inference_mode():
            output = self.model.generate(
                **batch,
                do_sample=True,
                temperature=config.temperature,
                top_p=config.top_p,
                top_k=config.top_k,
                max_new_tokens=config.max_new_tokens,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        new = output[:, batch["input_ids"].shape[1] :]
        return self.tokenizer.batch_decode(new, skip_special_tokens=True)


class DescriptionGenerator:
    """Sample descriptions until each class has enough different ones."""

    def __init__(self, model: ChatModel) -> None:
        """Use an already loaded language model."""
        self.model, self.config = model, model.config

    @staticmethod
    def parse(completion: str) -> list[str]:
        """Numbered lines of at least three words, quotes removed."""
        return [text for text in numbered(completion) if len(text.split()) >= _MIN_WORDS]

    def generate(self, benchmark: BaseBenchmark) -> Descriptions:
        """The first ``count`` descriptions per class that differ in their words."""
        config = self.config
        classes: list[tuple[str, ...]] = []
        for label, name in enumerate(benchmark.class_names):
            prompt = config.prompt.build(name, config.per_call)
            unique: dict[str, str] = {}
            calls = 0
            while len(unique) < config.count and calls < config.max_calls:
                completions = self.model.complete(prompt, label * config.max_calls + calls)
                calls += len(completions)
                for text in (t for c in completions for t in self.parse(c)):
                    unique.setdefault(word_key(text), text)
                log.info("%s: %d descriptions after %d calls", name, len(unique), calls)
            if len(unique) < config.count:
                message = f"{name}: only {len(unique)} descriptions after {calls} calls"
                raise GenerationError(message)
            classes.append(tuple(unique.values())[: config.count])
        return Descriptions(benchmark.class_names, tuple(classes))
