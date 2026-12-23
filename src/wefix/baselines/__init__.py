"""Baselines -- the comparison methods of Tab. 1, on the same models and splits.

Directory structure:
├── _base.py               # BaseBaseline contract; BaselineInputs: embeddings of a setting
├── _projections.py        # Orth-Cali, PRISM-mini and RoboShot: linear maps from prompts
├── _tie.py                # TIE*: translation along inferred attribute directions
├── _b2t.py                # B2T: discovered keywords in the class prompts
├── _dial.py               # DIAL+: sparse-autoencoder features, label-free
├── _ttr.py                # TTR: test-time segmentation of the patches
├── _interpretability.py   # TextSpan (heads) and SITH (singular vectors)
└── _runner.py             # BaselineRunner: selection on validation, one test run
"""

from ._b2t import B2T
from ._base import BaseBaseline, BaselineInputs
from ._dial import DialPlus
from ._interpretability import SITH, TextSpan
from ._projections import OrthCali, PrismMini, RoboShot
from ._runner import BaselineRunner
from ._tie import ATTRIBUTES as TIE_ATTRIBUTES
from ._tie import OBJECTS as TIEObjects
from ._tie import TEMPLATE as TIETemplate
from ._tie import TIEStar
from ._ttr import TTR

BASELINES: dict[str, type[BaseBaseline]] = {
    method.name: method
    for method in (OrthCali, PrismMini, TIEStar, TextSpan, SITH, B2T, TTR, DialPlus, RoboShot)
}

__all__ = [
    "B2T",
    "BASELINES",
    "SITH",
    "TIE_ATTRIBUTES",
    "TTR",
    "BaseBaseline",
    "BaselineInputs",
    "BaselineRunner",
    "DialPlus",
    "OrthCali",
    "PrismMini",
    "RoboShot",
    "TIEObjects",
    "TIEStar",
    "TIETemplate",
    "TextSpan",
]
