"""Stage 1, naming: which attribute accompanies each class (paper Sec. 3.2).

Directory structure:
├── _prompts.py        # Every request sent to the LLM
├── _descriptions.py   # ChatModel and the scene descriptions sampled from it
├── _subclass_names.py # Subclass names sampled from the LLM (Supp. A.4)
├── _masking.py        # Removes the class names from the descriptions
├── _text_space.py     # Centred text embeddings and prompt ensembles
├── _vocabulary.py     # Candidate words and the class-synonym filter
├── _shifts.py         # Word directions
├── _selection.py      # Word ranking, d_attr, and d_spur by within-class 2-means
└── _directions.py     # Directions: the stage's output, saved per setting
"""

from ._descriptions import ChatModel, DescriptionGenerator, Descriptions, GenerationConfig
from ._directions import Directions, SemanticAtoms
from ._masking import ClassNameMask
from ._prompts import NAME_REQUEST, PROMPT
from ._selection import (
    FILTER_THRESHOLD,
    WORDS_PER_SIDE,
    ContextGrounding,
    Contexts,
    GroundedDirections,
    WordList,
    WordSelection,
    WordSelector,
)
from ._shifts import BASE_PROMPT, FRAMES, WordShifts
from ._subclass_names import NAMES_PER_CLASS, SubclassNameGenerator, SubclassNames
from ._text_space import TextSpace
from ._vocabulary import Vocabulary, robust_z

__all__ = [
    "BASE_PROMPT",
    "FILTER_THRESHOLD",
    "FRAMES",
    "NAMES_PER_CLASS",
    "NAME_REQUEST",
    "PROMPT",
    "WORDS_PER_SIDE",
    "ChatModel",
    "ClassNameMask",
    "ContextGrounding",
    "Contexts",
    "DescriptionGenerator",
    "Descriptions",
    "Directions",
    "GenerationConfig",
    "GroundedDirections",
    "SemanticAtoms",
    "SubclassNameGenerator",
    "SubclassNames",
    "TextSpace",
    "Vocabulary",
    "WordList",
    "WordSelection",
    "WordSelector",
    "WordShifts",
    "robust_z",
]
