"""WeFix and WeFix+ on one setting: naming, locating, removing, evaluating."""

from __future__ import annotations

import json
import logging
from enum import StrEnum
from functools import cached_property
from typing import TYPE_CHECKING

import torch

from wefix.benchmarks import BaseBenchmark, ImageLoader, load_benchmark
from wefix.clip import CLIPModel
from wefix.evaluation import EditEvaluator, EditResult
from wefix.exceptions import MissingArtifactError
from wefix.locating import BaseScorer, ComponentMap, WeFixPlusScorer, WeFixScorer
from wefix.naming import (
    FILTER_THRESHOLD,
    WORDS_PER_SIDE,
    ClassNameMask,
    ContextGrounding,
    Contexts,
    Descriptions,
    Directions,
    TextSpace,
    Vocabulary,
    WordSelection,
    WordSelector,
    WordShifts,
)
from wefix.removing import (
    EDITED_LAYERS,
    Budget,
    ComponentEditor,
    ReferenceConstants,
    ReferenceImages,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from torch import Tensor

    from ._paths import Workspace
    from ._settings import Setting

log = logging.getLogger(__name__)


class VARIANT(StrEnum):
    """The two methods of the paper."""

    WEFIX = "wefix"
    WEFIX_PLUS = "wefix_plus"


SCORERS: dict[VARIANT, BaseScorer] = {
    VARIANT.WEFIX: WeFixScorer(),
    VARIANT.WEFIX_PLUS: WeFixPlusScorer(),
}


class SettingPipeline:
    """Runs the stages of one setting, reusing artifacts already on disk.

    Every stage writes its output to ``workspace.artifacts``; a stage whose output is
    in the weights bundle therefore only loads it.
    """

    def __init__(
        self,
        setting: Setting,
        workspace: Workspace,
        device: str = "cuda",
        workers: int = 8,
        layers: int = EDITED_LAYERS,
    ) -> None:
        """Bind the setting; models and data are loaded on first use."""
        self.layers = layers
        self.setting, self.workspace = setting, workspace
        self.device, self.workers = device, workers
        self.benchmark: BaseBenchmark = load_benchmark(setting.benchmark, workspace.data)

    # --- Model and text space ---

    @cached_property
    def model(self) -> CLIPModel:
        """The model under study: pretrained, or fine-tuned on correlated data."""
        adapter = None
        if self.benchmark.fine_tuned:
            adapter = self.workspace.adapter(self.setting)
            if not adapter.exists():
                message = f"{adapter} not found: run `wefix finetune` or download the bundle"
                raise MissingArtifactError(message)
        return CLIPModel.load(self.setting.backbone, adapter, self.device)

    @cached_property
    def texts(self) -> TextSpace:
        """Text encoder centred on its ConceptNet mean."""
        path = self.workspace.text_mean(self.setting)
        if not path.exists():
            log.info("%s: computing the ConceptNet text mean", self.setting)
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(TextSpace.compute_mean(self.model, self.workspace.lexicon), path)
        return TextSpace(self.model, torch.load(path, weights_only=True))

    @cached_property
    def classifier(self) -> Tensor:
        """Zero-shot classifier: one unit vector per class."""
        return self.texts.classifier(self.benchmark.class_names)

    # --- Naming ---

    @cached_property
    def vocabulary(self) -> Vocabulary:
        """Candidate words."""
        return Vocabulary.load()

    @cached_property
    def shifts(self) -> Tensor:
        """Word directions of the whole vocabulary."""
        path = self.workspace.shifts(self.setting)
        if not path.exists():
            log.info("%s: computing word directions", self.setting)
            path.parent.mkdir(parents=True, exist_ok=True)
            shifts = WordShifts.compute(
                self.texts,
                self.vocabulary.words,
                self.benchmark.word_subjects(),
                self.benchmark.word_precision,
            )
            torch.save(shifts, path)
        return torch.load(path, weights_only=True)

    @cached_property
    def class_similarity(self) -> Tensor:
        """Sentence-BERT similarity of every word with the class names."""
        path = self.workspace.artifacts / "shared" / f"word_filter_{self.setting.benchmark}.pt"
        if not path.exists():
            mean = torch.load(self.workspace.sentence_mean, weights_only=True)
            similarity = self.vocabulary.class_similarity(
                self.benchmark.class_names, mean, self.device
            )
            torch.save(similarity, path)
        return torch.load(path, weights_only=True)

    def embed_descriptions(self, source: Descriptions, *, masked: bool = True) -> Contexts:
        """Descriptions of each class in the text space, class names removed."""
        mask = ClassNameMask(self.benchmark.class_names)
        texts = [mask(t) if masked else t for group in source.texts for t in group]
        classes = torch.tensor([label for label, g in enumerate(source.texts) for _ in g])
        batches = [
            self.model.encode_texts(texts[i : i + 512]).cpu() for i in range(0, len(texts), 512)
        ]
        return Contexts(torch.cat(batches), classes)

    def description_contexts(self, name: str = "scene", *, masked: bool = True) -> Contexts:
        """Contexts of a saved description file."""
        source = Descriptions.load(self.workspace.descriptions(self.setting.benchmark, name))
        return self.embed_descriptions(source, masked=masked)

    @cached_property
    def image_contexts(self) -> Contexts:
        """Unlabelled task images with the class the unedited model predicts.

        The paper's tables use the benchmark's training images; labels are not read.
        """
        images = self.benchmark.training().dataset(self.model.transform)
        embeddings = self.model.encode_images(ImageLoader.make(images, workers=self.workers))
        return Contexts(embeddings, (embeddings @ self.classifier.cpu().T).argmax(-1))

    def name(
        self,
        contexts: Contexts,
        *,
        threshold: float = FILTER_THRESHOLD,
        count: int = WORDS_PER_SIDE,
        shifts: Tensor | None = None,
        subclasses: Sequence[str] | None = None,
    ) -> Directions:
        """Naming stage: rank words along the contexts' contrast, then ground them.

        The keyword arguments override the paper's defaults for the studies.
        """
        words = WordSelector.select(
            self.shifts if shifts is None else shifts,
            self.vocabulary.words,
            contexts.direction(),
            Vocabulary.allowed(self.class_similarity, threshold),
            count,
        )
        return self.ground(contexts, words, subclasses)

    def ground(
        self,
        contexts: Contexts,
        words: WordSelection,
        subclasses: Sequence[str] | None = None,
    ) -> Directions:
        """Second half of the naming stage, for words chosen elsewhere."""
        grounded = ContextGrounding.ground(contexts, words.direction)
        return Directions.build(self.texts, self.benchmark, words, grounded, subclasses)

    def directions(self, variant: VARIANT) -> Directions:
        """Named attribute of a variant, computed once and saved."""
        path = self.workspace.directions(self.setting, variant.value)
        if not path.exists():
            log.info("%s: naming the attribute (%s)", self.setting, variant.value)
            plus = variant is VARIANT.WEFIX_PLUS
            self.name(self.image_contexts if plus else self.description_contexts()).save(path)
        return Directions.load(path)

    # --- Locating and removing ---

    @cached_property
    def editor(self) -> ComponentEditor:
        """Editor of the image encoder's last blocks (four in the paper)."""
        return ComponentEditor(self.model.image_encoder, self.layers)

    @cached_property
    def reference(self) -> ReferenceConstants:
        """Constants of the CC3M reference images."""
        path = self.workspace.reference(self.setting, self.layers)
        if not path.exists():
            log.info("%s: measuring reference constants", self.setting)
            images = ReferenceImages(self.workspace.reference_images, self.model.transform)
            constants = ReferenceConstants.measure(
                self.editor, images, self.device, workers=self.workers
            )
            constants.save(path)
        return ReferenceConstants.load(path)

    def scores(self, directions: Directions, scorer: BaseScorer) -> Tensor:
        """Score of every component."""
        mapping = ComponentMap(self.model.image_encoder, self.reference.image_mean)
        return scorer.score(self.editor.components, mapping, directions).cpu()

    # --- Evaluating ---

    @cached_property
    def evaluator(self) -> EditEvaluator:
        """Validation and test images behind the cached unedited blocks."""
        return EditEvaluator(
            self.model, self.benchmark, self.editor, self.classifier, workers=self.workers
        )

    def run(self, variant: VARIANT) -> EditResult:
        """Name, locate, remove and evaluate; write metrics, scores and predictions."""
        scores = self.scores(self.directions(variant), SCORERS[variant])
        result = self.evaluator.select_and_test(scores, self.reference.coefficients)
        self.write(variant.value, result, scores)
        return result

    def baseline(self) -> EditResult:
        """The unedited model."""
        nothing = torch.zeros_like(self.editor.components.values, dtype=torch.bool)
        result = self.evaluator.run(nothing, self.reference.coefficients)
        self.write("base", result)
        return result

    def export(self, variant: VARIANT, budget: int | None = None) -> Path:
        """Save the edited model in OpenCLIP's own format and return its path.

        The edit is written into an ordinary attention layer: the head's value-output
        matrix is factored back into value and output projections.
        """
        if budget is None:
            path = self.workspace.output(self.setting) / f"{variant.value}.json"
            if not path.exists():
                message = f"{path} not found: run `wefix run` first or pass a budget"
                raise MissingArtifactError(message)
            budget = int(json.loads(path.read_text(encoding="utf-8"))["budget"])
        scores = self.scores(self.directions(variant), SCORERS[variant])
        self.editor.apply(Budget.top(scores, budget), self.reference.coefficients)
        path = self.workspace.output(self.setting) / f"{variant.value}_open_clip.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.editor.open_clip_state(self.model.native), path)
        self.editor.restore()
        return path

    def write(self, method: str, result: EditResult, scores: Tensor | None = None) -> None:
        """Save one method's metrics (JSON) and tensors."""
        path = self.workspace.output(self.setting) / f"{method}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        metrics = {
            "method": method,
            "budget": result.budget,
            **{
                split: {
                    "worst_group": metric.worst_group,
                    "accuracy": metric.accuracy,
                    "groups": {"/".join(map(str, k)): v for k, v in metric.groups.items()},
                }
                for split, metric in (("validation", result.validation), ("test", result.test))
            },
        }
        path.write_text(json.dumps(metrics, indent=1), encoding="utf-8")
        torch.save({"test_logits": result.test_logits, "scores": scores}, path.with_suffix(".pt"))
        log.info(
            "%s %s: K=%d, test WG %.1f (acc %.1f)",
            self.setting,
            method,
            result.budget,
            result.test.worst_group,
            result.test.accuracy,
        )
