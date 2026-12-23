"""Stage 2, locating: which components carry the attribute into the decision (Sec. 3.3).

Directory structure:
└── _scores.py   # ComponentMap, SemanticGate and the WeFix / WeFix+ scorers
"""

from ._scores import (
    TERM,
    BaseScorer,
    ComponentMap,
    SemanticGate,
    WeFixPlusScorer,
    WeFixScorer,
)

__all__ = [
    "TERM",
    "BaseScorer",
    "ComponentMap",
    "SemanticGate",
    "WeFixPlusScorer",
    "WeFixScorer",
]
