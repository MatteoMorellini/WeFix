"""Remove the class names from the descriptions before they are encoded."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

_SUFFIXES = "s|es|e"


class ClassNameMask:
    """Delete the words that distinguish one class name from the other.

    For "celebrity with dark hair" and "celebrity with blond hair" these are "dark"
    and "blond"; shared words are kept. The descriptions then differ only in what
    accompanies each class.
    """

    def __init__(self, class_names: Sequence[str]) -> None:
        """Compile the pattern matching either class's distinguishing words."""
        words = [set(re.findall(r"[a-z]+", name.lower())) for name in class_names]
        self.tokens = sorted(set.union(*words) - set.intersection(*words))
        names = "|".join(sorted(self.tokens, key=len, reverse=True))
        self._pattern = re.compile(rf"\b(?:{names})(?:{_SUFFIXES})?\b", re.IGNORECASE)

    def __call__(self, text: str) -> str:
        """The description without class names, whitespace collapsed."""
        return " ".join(self._pattern.sub("", text).split())
