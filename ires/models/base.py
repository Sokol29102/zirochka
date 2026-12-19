"""The interface every model in this package satisfies.

Deliberately minimal, because `ires/cv.py` only ever needs `fit` and `predict`:
`oof_predictions` calls `model_factory()` once per fold, fits on the training
rows of that fold and predicts the held-out rows. Anything a model needs beyond
the feature frame (one-hot encoding, tokenisation, a GPU) it does for itself
inside `fit`, from the `sequence` column.

Two rules that are easy to break and expensive to debug:

1. `fit` receives `y` with NaN for unmeasured cell types (88 rows have no
   `rel_hepa`). Drop those rows **for that cell type's model only**. Never drop
   them from the frame: they carry a quarter of the mtubes and tcell positives.
2. `predict` must return finite values for every row and every cell type. The
   submission is rejected on non-finite or non-positive ratios, and a fold that
   returns NaN silently poisons the out-of-fold score.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np
import pandas as pd


class BaseModel(Protocol):
    """Structural interface -- implementations need not subclass this."""

    def fit(self, X: pd.DataFrame, y: dict[str, np.ndarray]) -> "BaseModel":
        """Fit on the feature frame `X` and the per-cell log2 targets `y`.

        `X` has one row per sequence. `y` maps each cell type in
        `src.data.CELLS` to a float array of log2 activity, NaN where the cell
        type was not measured. Returns self.
        """
        ...

    def predict(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        """Predict log2 activity. Returns one finite array per cell type,
        aligned to the rows of `X`. Ratios and calibration are applied later by
        `src.calibrate`, so predict in log2 space."""
        ...


def check_predictions(pred: dict[str, np.ndarray], n_rows: int, cells) -> None:
    """Fail loudly rather than let a bad fold through into the score."""
    for cell in cells:
        if cell not in pred:
            raise ValueError(f"model returned no prediction for {cell!r}")
        arr = np.asarray(pred[cell], dtype=float)
        if arr.shape != (n_rows,):
            raise ValueError(f"{cell}: expected shape {(n_rows,)}, got {arr.shape}")
        if not np.isfinite(arr).all():
            n_bad = int((~np.isfinite(arr)).sum())
            raise ValueError(f"{cell}: {n_bad} non-finite predictions")
