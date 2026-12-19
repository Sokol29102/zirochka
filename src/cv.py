"""Grouped cross-validation. The grouping key is `cluster` and nothing else:
sequence-identity clusters share homology, so a random split leaks."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from .data import CELLS
from .scoring import Score, score


def oof_predictions(X: pd.DataFrame, y: dict[str, np.ndarray], groups, model_factory,
                    n_splits: int = 5) -> dict[str, np.ndarray]:
    n = len(X)
    oof = {c: np.full(n, np.nan) for c in CELLS}
    for tr, te in GroupKFold(n_splits=n_splits).split(X, groups=groups):
        m = model_factory().fit(X.iloc[tr], {c: np.asarray(y[c], float)[tr] for c in CELLS})
        p = m.predict(X.iloc[te])
        for c in CELLS:
            oof[c][te] = p[c]
    return oof


def cv_score(X, y, groups, model_factory, n_splits: int = 5,
             r_hi: str = "fold") -> tuple[Score, dict[str, np.ndarray]]:
    oof = oof_predictions(X, y, groups, model_factory, n_splits)
    return score(y, oof, r_hi=r_hi), oof
