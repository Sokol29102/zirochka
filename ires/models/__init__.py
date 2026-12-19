"""Model implementations. All satisfy the `BaseModel` interface in `base.py`.

`build(name)` returns a zero-argument factory, which is what `ires.cv` wants:
cross-validation needs a *fresh* model per fold, never a refitted one.

Measured grouped-CV totals (5-fold `GroupKFold` on `cluster`, fold-recomputed
`R_hi`, seed 20261220) -- see each module's docstring for the breakdown:

    gbm     33.08 / 75 features only, 35.85 / 75 as configured in train.py
    cnn     23.61 / 75
    ridge   21.66 / 75

Only `gbm` is a candidate for submission. `cnn` and `ridge` are kept so the
negative result stays reproducible instead of becoming folklore.

Adding a model
--------------

Drop `ires/models/<name>.py` into this package and end it with::

    MODEL = YourModel              # the class, not an instance
    NEEDS_SEQUENCES = True         # optional; omit for tabular features
    NEEDS_STRUCTURE = True         # optional; adds the ViennaRNA columns

Nothing here needs editing: `--model <name>` works on the next run. The three
models above keep explicit branches in `build` because they carry measured
defaults and a lazily imported backend, not because registration is manual.

That matters with three people and a day left. A hand-maintained registry is
one shared file that everyone adding a model has to edit, so every experiment
is a merge conflict against every other. Discovery by filename makes a new
model exactly one new file, touching nothing anyone else is editing.
"""
from __future__ import annotations

import importlib
from pathlib import Path
from typing import Callable

from .base import BaseModel, check_predictions

# Default hyperparameters for the submission model, as measured in train.py.
GBM_DELTA_WEIGHT = 0.6
GBM_ACTIVES_WEIGHT = 0.4

__all__ = ["BaseModel", "check_predictions", "build", "MODELS", "BUILTIN_MODELS",
           "discovered_models", "needs_sequences", "needs_structure"]

#: Models with an explicit branch in `build`, for their defaults and lazy imports.
BUILTIN_MODELS = ("gbm", "cnn", "ridge")

#: Files in this package that are not models.
_NOT_MODELS = {"__init__", "base"}


def discovered_models() -> tuple[str, ...]:
    """Model modules found by filename, builtins excluded. Reads the directory
    only -- importing every module here would drag torch and transformers into
    the submission path, which is meant to need neither."""
    here = Path(__file__).parent
    names = sorted(p.stem for p in here.glob("*.py")
                   if p.stem not in _NOT_MODELS and not p.stem.startswith("_"))
    return tuple(n for n in names if n not in BUILTIN_MODELS)


#: Every model that `--model` accepts. Evaluated at import, so a new file is
#: picked up on the next run, not on the next edit of this file.
MODELS = BUILTIN_MODELS + discovered_models()


def _load_discovered(name: str):
    """Import `ires.models.<name>` and return the class it publishes as MODEL."""
    try:
        module = importlib.import_module(f".{name}", __package__)
    except ImportError as exc:
        raise ValueError(
            f"unknown model {name!r}; choose from {MODELS}, or add "
            f"ires/models/{name}.py publishing `MODEL = YourModel`") from exc
    model = getattr(module, "MODEL", None)
    if model is None:
        raise ValueError(
            f"ires/models/{name}.py defines no `MODEL`. End the file with "
            f"`MODEL = YourModel` -- the class itself, not an instance.")
    if isinstance(model, type) is False:
        raise ValueError(f"ires/models/{name}.py sets MODEL to {model!r}; "
                         "it must be the class, so cv can build one per fold.")
    return model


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
    model = _load_discovered(name)
    return lambda: model(**kwargs)


def needs_sequences(name: str) -> bool:
    """True for models that read the raw `sequence` column rather than the
    tabular feature frame. A discovered model declares it with a module-level
    `NEEDS_SEQUENCES = True`; the default is tabular features."""
    if name in BUILTIN_MODELS:
        return name in ("cnn", "ridge")
    module = importlib.import_module(f".{name}", __package__)
    return bool(getattr(module, "NEEDS_SEQUENCES", False))


def needs_structure(name: str) -> bool:
    """True for models that want `ires.structure` columns beside the tabular
    ones. Declared with a module-level `NEEDS_STRUCTURE = True`; the default is
    False, so no model acquires a ViennaRNA dependency by accident -- the
    submission path must keep working on a machine without it."""
    if name in BUILTIN_MODELS:
        return False
    module = importlib.import_module(f".{name}", __package__)
    return bool(getattr(module, "NEEDS_STRUCTURE", False))
