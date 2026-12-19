"""Grouped cross-validation. The grouping key is `cluster` and nothing else:
sequence-identity clusters share homology, so a random split leaks."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from .data import CELLS
from .scoring import Score, score


def group_folds(groups, n_splits: int = 5, seed: int | None = None):
    """Grouped folds, optionally from a different partition each time.

    `GroupKFold` does not shuffle, and the pinned scikit-learn has no shuffle
    argument, so every call returns the same five folds. A spread measured
    across those five is within-partition only and understates the real
    uncertainty. With a seed, groups are shuffled and then assigned greedily to
    whichever fold currently holds fewest rows, which keeps folds balanced the
    way GroupKFold does while giving a genuinely different partition.
    """
    groups = np.asarray(groups)
    if seed is None:
        idx = np.arange(len(groups)).reshape(-1, 1)
        return list(GroupKFold(n_splits=n_splits).split(idx, groups=groups))
    uniq, counts = np.unique(groups, return_counts=True)
    order = np.random.RandomState(seed).permutation(len(uniq))
    load = np.zeros(n_splits, dtype=int)
    assign = {}
    for j in order:
        f = int(np.argmin(load))
        assign[uniq[j]] = f
        load[f] += counts[j]
    fold_of = np.array([assign[g] for g in groups])
    return [(np.flatnonzero(fold_of != f), np.flatnonzero(fold_of == f))
            for f in range(n_splits)]


def oof_predictions(X: pd.DataFrame, y: dict[str, np.ndarray], groups, model_factory,
                    n_splits: int = 5, seed: int | None = None) -> dict[str, np.ndarray]:
    n = len(X)
    oof = {c: np.full(n, np.nan) for c in CELLS}
    groups = np.asarray(groups)
    for tr, te in group_folds(groups, n_splits, seed):
        m = model_factory().fit(X.iloc[tr], {c: np.asarray(y[c], float)[tr] for c in CELLS},
                                groups=groups[tr])
        p = m.predict(X.iloc[te])
        for c in CELLS:
            oof[c][te] = p[c]
    return oof


def cv_score(X, y, groups, model_factory, n_splits: int = 5,
             r_hi: str = "fold") -> tuple[Score, dict[str, np.ndarray]]:
    oof = oof_predictions(X, y, groups, model_factory, n_splits)
    return score(y, oof, r_hi=r_hi), oof


def per_fold_scores(y, groups, pred: dict[str, np.ndarray], X=None,
                    n_splits: int = 5, r_hi: str = "fold") -> np.ndarray:
    """Score each fold separately. The pooled total is one number with no error
    bar; the spread between folds says which differences are worth believing.
    Here it is about +/- 1.2 points, so a change under ~1 point is not
    distinguishable from fold noise however it is obtained."""
    n = len(next(iter(pred.values())))
    idx = np.arange(n).reshape(-1, 1)
    totals = []
    for _, te in GroupKFold(n_splits=n_splits).split(idx, groups=groups):
        totals.append(score({c: np.asarray(y[c], float)[te] for c in CELLS},
                            {c: np.asarray(pred[c], float)[te] for c in CELLS},
                            r_hi=r_hi).total)
    return np.array(totals)
