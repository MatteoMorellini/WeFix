"""Budgets, metrics, text masking and settings."""

import torch

from wefix import BENCHMARK, MAIN_SETTINGS, Backbone, Setting
from wefix.benchmarks import LabelledImages
from wefix.evaluation import GroupMetrics, PairedBootstrap
from wefix.naming import ClassNameMask, Vocabulary
from wefix.removing import Budget


def test_the_paper_has_27_settings() -> None:
    assert len({setting.slug for setting in MAIN_SETTINGS}) == 27
    backbone = Backbone.parse("ViT-B-32/openai")
    assert Setting(BENCHMARK.CELEBA, backbone).slug == "celeba_ViT-B-32_openai"


def test_budget_grid_scales_with_the_encoder() -> None:
    assert Budget.grid(4096) == (0, 64, 205, 614, 1229, 2458, 3277)
    assert Budget.grid(3072)[-1] == 2458


def test_only_positive_scores_are_removed() -> None:
    scores = torch.tensor([[0.0, 3.0], [1.0, 0.0]])
    assert Budget.top(scores, 3).tolist() == [[False, True], [True, False]]
    assert Budget.candidates(torch.zeros(1, 4096)) == (0,)


def test_worst_group() -> None:
    images = LabelledImages(
        files=(),
        labels=torch.tensor([0, 0, 1, 1]),
        attributes=torch.tensor([[0], [1], [0], [1]]),
    )
    logits = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]])
    metrics = GroupMetrics.compute(logits, images)
    assert metrics.worst_group == 0
    assert metrics.accuracy == 75
    assert metrics.groups[1, 1] == 100


def test_class_names_are_masked() -> None:
    mask = ClassNameMask(("celebrity with dark hair", "celebrity with blond hair"))
    assert mask("A Blonde celebrity on a beach") == "A celebrity on a beach"


def test_vocabulary_is_complete() -> None:
    assert len(Vocabulary.load()) == 19_393


def test_bootstrap_interval() -> None:
    labels = torch.arange(200) % 2
    images = LabelledImages(
        files=(), labels=labels, attributes=(torch.arange(200) // 2 % 2)[:, None]
    )
    right = torch.nn.functional.one_hot(labels, 2).float()
    half = right.clone()
    half[::3] = half[::3].flip(1)
    assert PairedBootstrap(200).interval([(right, right, images)]) == (0, 0, 0)
    mean, low, high = PairedBootstrap(200).interval([(right, half, images)])
    assert 0 < low < mean < high
