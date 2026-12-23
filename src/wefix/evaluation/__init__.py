"""Metrics and the evaluation protocol.

Directory structure:
├── _metrics.py    # GroupMetrics (worst group, accuracy) and PairedBootstrap
└── _protocol.py   # EditEvaluator: budget on validation, then test
"""

from ._metrics import GroupMetrics, PairedBootstrap
from ._protocol import CachedSplit, EditEvaluator, EditResult

__all__ = ["CachedSplit", "EditEvaluator", "EditResult", "GroupMetrics", "PairedBootstrap"]
