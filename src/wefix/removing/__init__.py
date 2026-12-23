"""Stage 3, removing: replace the located components by constants (paper Sec. 3.4).

Directory structure:
├── _components.py   # Components and ComponentEditor (mean ablation in the weights)
├── _protected.py    # Class-preserving mean ablation (Supp. B.6)
├── _reference.py    # Reference constants measured on CC3M images
├── _controls.py     # Whole-head and random removals (Tab. 3)
└── _budget.py       # Budget grid and top-K masks
"""

from ._budget import Budget
from ._components import EDITED_LAYERS, ComponentEditor, Components
from ._controls import RemovalControls
from ._protected import PROTECTION, ProtectedReset, ResetRule
from ._reference import REFERENCE_COUNT, ReferenceConstants, ReferenceImages

__all__ = [
    "EDITED_LAYERS",
    "PROTECTION",
    "REFERENCE_COUNT",
    "Budget",
    "ComponentEditor",
    "Components",
    "ProtectedReset",
    "ReferenceConstants",
    "ReferenceImages",
    "RemovalControls",
    "ResetRule",
]
