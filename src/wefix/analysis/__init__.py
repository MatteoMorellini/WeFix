"""Analysis -- what the method selected, in words and images.

Directory structure:
├── _base.py        # BaseAnalysis: one analysis of one setting
├── _words.py       # words selected by WeFix and WeFix+ (Supp. Tab. 14)
├── _components.py  # ConceptNet concepts of the top components (Supp. Tab. 15)
├── _images.py      # images and AUCs along the word direction (Supp. Tab. 16, Figs. 6-8)
└── _saliency.py    # gradient-times-activation maps (Fig. 3)
"""

from ._base import BaseAnalysis
from ._components import ComponentConcepts, ConceptDecoder
from ._images import DirectionImages
from ._saliency import Saliency
from ._words import SelectedWords

ANALYSES: dict[str, type[BaseAnalysis]] = {
    analysis.name: analysis
    for analysis in (SelectedWords, ComponentConcepts, DirectionImages, Saliency)
}

__all__ = [
    "ANALYSES",
    "BaseAnalysis",
    "ComponentConcepts",
    "ConceptDecoder",
    "DirectionImages",
    "Saliency",
    "SelectedWords",
]
