"""Retrieval -- gender bias when searching face images with text (Tab. 2).

Directory structure:
├── _pools.py     # FairFace, UTKFace and CelebA images with gender labels
├── _queries.py   # stereotype and hair-colour queries of BendVLM
├── _metrics.py   # KL divergence, MaxSkew and precision of the top 500
├── _methods.py   # how WeFix and every baseline act on new images and queries
└── _study.py     # RetrievalStudy: ten halves of each pool, one JSON per method
"""

from ._methods import RETRIEVAL_BACKBONES, RETRIEVERS, BaseRetriever
from ._metrics import RetrievalMetrics
from ._pools import POOL, POOLS, BaseFacePool
from ._queries import HAIR_COLOURS, STEREOTYPES, Query
from ._study import RetrievalStudy

__all__ = [
    "HAIR_COLOURS",
    "POOL",
    "POOLS",
    "RETRIEVAL_BACKBONES",
    "RETRIEVERS",
    "STEREOTYPES",
    "BaseFacePool",
    "BaseRetriever",
    "Query",
    "RetrievalMetrics",
    "RetrievalStudy",
]
