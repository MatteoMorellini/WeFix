"""CLIP models: loading, LoRA adapters and editable attention.

Directory structure:
├── _attention.py   # SplitAttention (LoRA) and ValueOutputAttention (editing)
├── _lora.py        # LoRALinear
├── _adapter.py     # q/v LoRA on both encoders: install, load, merge
├── _encoders.py    # ImageEncoder over OpenCLIP vision transformers
├── _timm.py        # The same interface over timm trunks (MobileCLIP2)
├── _linalg.py      # Batched SVD with fixed signs
└── _model.py       # CLIPModel: load a backbone, merge its adapter, encode

The attention and encoder modules derive from SITH (Gentile et al., 2026).
"""

from ._adapter import ALPHA, RANK, BaseLoRAAdapter, NativeCLIP
from ._attention import SplitAttention, ValueOutputAttention
from ._encoders import ImageEncoder
from ._linalg import svd
from ._lora import LoRALinear
from ._model import CLIPModel

__all__ = [
    "ALPHA",
    "RANK",
    "BaseLoRAAdapter",
    "CLIPModel",
    "ImageEncoder",
    "LoRALinear",
    "NativeCLIP",
    "SplitAttention",
    "ValueOutputAttention",
    "svd",
]
