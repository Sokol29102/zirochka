"""Model implementations. All satisfy the `BaseModel` interface in `base.py`.

`build(name)` returns a zero-argument factory, which is what `src.cv` wants:
cross-validation needs a *fresh* model per fold, never a refitted one.

Measured grouped-CV totals (5-fold `GroupKFold` on `cluster`, fold-recomputed
`R_hi`, seed 20261220) -- see each module's docstring for the breakdown:

    gbm     33.08 / 75 features only, 35.85 / 75 as configured in train.py
    cnn     23.61 / 75
    ridge   21.66 / 75

Only `gbm` is a candidate for submission. `cnn` and `ridge` are kept so the
negative result stays reproducible instead of becoming folklore.
"""
from __future__ import annotations

from typing import Callable

from .base import BaseModel, check_predictions

# Default hyperparameters for the submission model, as measured in train.py.
GBM_DELTA_WEIGHT = 0.6
GBM_ACTIVES_WEIGHT = 0.4

__all__ = ["BaseModel", "check_predictions", "build", "MODELS"]

MODELS = ("gbm", "cnn", "ridge")


def build(name: str, **kwargs) -> Callable[[], BaseModel]:
    """Return a factory for the named model. Imports lazily, so the `gbm` path
    never needs torch or transformers installed."""
    if name == "gbm":
        from .gbm import IresModel
        params = {"delta_weight": GBM_DELTA_WEIGHT,
                  "actives_weight": GBM_ACTIVES_WEIGHT, **kwargs}
        return lambda: IresModel(**params)
    if name == "cnn":
        from .cnn import CnnModel
        return lambda: CnnModel(**kwargs)
    if name == "ridge":
        from .ridge import RidgeEmbeddingModel
        # one shared embedding cache across folds: the language model is the
        # expensive part and the embeddings do not depend on the split
        shared: dict = {}
        return lambda: RidgeEmbeddingModel(cache=shared, **kwargs)
    raise ValueError(f"unknown model {name!r}; choose from {MODELS}")


def needs_sequences(name: str) -> bool:
    """True for models that read the raw `sequence` column rather than the
    tabular feature frame."""
    return name in ("cnn", "ridge")
