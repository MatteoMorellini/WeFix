"""Variants of WeFix reported in the paper's ablations and supplement.

Directory structure:
├── _base.py            # BaseStudy: rows evaluated on one setting
├── _ablation.py        # Tab. 3
├── _naming.py          # Supp. Tabs. 5, 11, 12, 13
├── _robustness.py      # Supp. Figs. 4 and 5
└── _shared_budget.py   # Supp. B.6; one rule per backbone
"""

from ._ablation import AblationStudy
from ._base import BaseStudy
from ._naming import DescriptionStudy, SubclassNameStudy, WordListStudy
from ._robustness import BudgetStudy, HyperparameterStudy, LayerStudy
from ._shared_budget import BudgetRule, EditRule, SharedBudgetStudy

STUDIES: dict[str, type[BaseStudy]] = {
    study.name: study
    for study in (
        AblationStudy,
        WordListStudy,
        DescriptionStudy,
        SubclassNameStudy,
        HyperparameterStudy,
        LayerStudy,
        BudgetStudy,
    )
}

__all__ = [
    "STUDIES",
    "AblationStudy",
    "BaseStudy",
    "BudgetRule",
    "BudgetStudy",
    "DescriptionStudy",
    "EditRule",
    "HyperparameterStudy",
    "LayerStudy",
    "SharedBudgetStudy",
    "SubclassNameStudy",
    "WordListStudy",
]
