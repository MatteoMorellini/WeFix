"""LoRA fine-tuning that induces the shortcut on CelebA and UrbanCars.

Directory structure:
└── _trainer.py   # FineTuningConfig and BiasedFineTuner
"""

from ._trainer import BiasedFineTuner, FineTuningConfig

__all__ = ["BiasedFineTuner", "FineTuningConfig"]
