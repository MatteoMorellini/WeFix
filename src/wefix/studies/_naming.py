"""Other sources of words, descriptions and subclass names (Supp. A.4, B.3, B.4)."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, TypedDict, override

import torch

from wefix._pipeline import VARIANT
from wefix.exceptions import MissingArtifactError
from wefix.locating import WeFixScorer
from wefix.naming import (
    NAME_REQUEST,
    PROMPT,
    Descriptions,
    SubclassNames,
    WordList,
    WordSelector,
    WordShifts,
)

from ._base import BaseStudy

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from wefix._pipeline import SettingPipeline
    from wefix.evaluation import EditResult
    from wefix.naming import Directions


class SignedWords(TypedDict):
    """Words that a method associates with class 1 and with class 0."""

    positive: list[str]
    negative: list[str]


def _evaluate(run: SettingPipeline, directions: Directions) -> EditResult:
    scores = run.scores(directions, WeFixScorer())
    return run.evaluator.select_and_test(scores, run.reference.coefficients)


class WordListStudy(BaseStudy):
    """The WeFix edit with the words of B2T, DIAL+, TTR and of the known bias."""

    name = "word_lists"
    shows = "Supp. Tab. 11"

    @staticmethod
    def _word_list(run: SettingPipeline, words: Sequence[str]) -> WordList:
        """Directions of the words; phrases outside the vocabulary are encoded."""
        known = {word: i for i, word in enumerate(run.vocabulary.words)}
        rows = {word: run.shifts[:, known[word]] for word in words if word in known}
        missing = [word for word in words if word not in known]
        if missing:
            encoded = WordShifts.compute(
                run.texts, missing, run.benchmark.word_subjects(), run.benchmark.word_precision
            )
            rows |= {word: encoded[:, i] for i, word in enumerate(missing)}
        return WordList(tuple(words), torch.stack([rows[word] for word in words], dim=1))

    @override
    def rows(self, run: SettingPipeline) -> Iterator[tuple[str, EditResult]]:
        path = run.workspace.word_lists(run.setting)
        if not path.exists():
            message = f"{path} not found: download the weights bundle"
            raise MissingArtifactError(message)
        sources: dict[str, SignedWords] = json.loads(path.read_text(encoding="utf-8"))
        contexts = run.description_contexts()
        for source, words in sources.items():
            selection = WordSelector.from_words(
                run.shifts,
                self._word_list(run, words["positive"]),
                self._word_list(run, words["negative"]),
            )
            yield source, _evaluate(run, run.ground(contexts, selection))


class DescriptionStudy(BaseStudy):
    """Other description requests, another LLM, and no LLM."""

    name = "descriptions"
    shows = "Supp. Tabs. 12 and 13"

    @override
    def rows(self, run: SettingPipeline) -> Iterator[tuple[str, EditResult]]:
        for name in (*(prompt.value for prompt in PROMPT), "scene_mistral"):
            yield name, _evaluate(run, run.name(run.description_contexts(name)))
        prompts = Descriptions.from_subclasses(run.benchmark)
        yield "subclass_prompts", _evaluate(run, run.name(run.embed_descriptions(prompts)))


class SubclassNameStudy(BaseStudy):
    """LLM names replace the benchmark's in the word directions and in the gates."""

    name = "subclass_names"
    shows = "Supp. Tab. 5"

    @override
    def rows(self, run: SettingPipeline) -> Iterator[tuple[str, EditResult]]:
        contexts = run.description_contexts()
        count = len(run.benchmark.word_subjects())
        for request in NAME_REQUEST:
            path = run.workspace.subclass_names(run.setting.benchmark, request.value)
            names = SubclassNames.load(path)
            shifts = WordShifts.compute(
                run.texts,
                run.vocabulary.words,
                names.word_subjects(count),
                run.benchmark.word_precision,
            )
            directions = run.name(contexts, shifts=shifts, subclasses=names.flat())
            yield request.value, _evaluate(run, directions)
        yield "benchmark_names", _evaluate(run, run.directions(VARIANT.WEFIX))
