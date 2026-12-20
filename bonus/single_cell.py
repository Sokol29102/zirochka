"""Bonus task: a specialist trained on ONE cell type's MPRA data only.

The organizers' bonus asks for a model that predicts activity in a single
cell type they nominate, whose "training set should include only the MPRA data
for specified cell type", scored on the same blocks as the main task except
cell-type discrimination, at up to 3 points each (9 in total).

Nothing in this file is reachable from the main submission path. It imports
`src/ires/` read-only and adds no name to it; `scripts/train.py` and
`scripts/predict.py` are untouched and produce byte-identical output.

WHY THE SHIPPED MODEL IS NOT ALREADY COMPLIANT
----------------------------------------------
The production model is per-cell-type in its heads but not in its training set.
Its prediction for cell type c is

    (1 - w) * direct_c  +  w * (level + offset_c)

where `level` is the mean of all three direct heads and `offset_c` comes from
the three pairwise delta heads, each fitted on a difference of two cell types'
labels. So production's hepa number is a function of the mtubes and tcell
labels, and the TabICL-on-hepa arm in notes/tabpfn.md -- which is a *head*
inside that architecture, not a model -- is not a specialist in the organizers'
sense either. The shared calibration shrinkage is the second coupling: one
lambda is chosen against the three-cell-type total.

WHAT IS COMPLIANT, AND WHY IT IS THE SAME ARCHITECTURE MINUS ONE PART
---------------------------------------------------------------------
The feature matrix is built by `ires.features.featurize(sequences)`, which
takes sequences and never sees a label, so there is no path by which another
cell type's measurements can enter a feature. With the delta reconciliation
switched off, production's own `predict` reduces to

    direct_c  +  actives_weight * z(actives_head_c)  +  hepa classifier, if c is hepa

and every one of those is fitted on `np.isfinite(y_c)` rows with `y_c` alone.
That is precisely what this file fits. The specialist is therefore not a new
model: it is the shipped architecture with the one component the rules forbid
removed, which is why it inherits the shipped hyperparameters unchanged.

The remaining coupling, the shared lambda, is handled by scoring and
calibrating with the other two cell types masked to NaN. `ires.scoring.score`
skips a cell type with no finite rows and `fit_calibration` then searches the
grid on this cell type's S3 alone -- S1 and S2 are invariant to a positive
affine map of the predictions, so lambda moves S3 and nothing else, exactly as
notes/s3-calibration.md describes for the main path.

WHAT WAS NOT RE-TUNED, DELIBERATELY
-----------------------------------
`ACTIVES_WEIGHT = 0.2` was fitted jointly with `DELTA_WEIGHT = 0.35` on the
main task. With the delta heads gone its optimum is probably elsewhere. It is
NOT refitted here. Refitting it would mean choosing a constant against the same
labels the specialist is then scored on, which is the selection-on-the-outcome
error REPORT.md section 6 records us having made once already. An inherited
constant is honest and reproducible; a refitted one would buy an unknown
fraction of a point and cost the ability to state what the number means.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ires.data import CELLS  # noqa: E402
from ires.model import (  # noqa: E402
    ACTIVES_PARAMS,
    HEPA_CLF_PARAMS,
    PARAMS,
    IresModel,
    _sample_weights,
    rank_gauss,
)

#: Inherited from scripts/train.py, not re-tuned. See the module docstring.
ACTIVES_WEIGHT = 0.2
HEPA_CLASSIFIER_WEIGHT = 0.30
RANK_TARGETS = True
#: Points per block in the bonus, against the main task's 7 / 6 / 5.
BONUS_BLOCK_POINTS = {"s1": 3.0, "s2": 3.0, "s3": 3.0}
MAIN_BLOCK_POINTS = {"s1": 7.0, "s2": 6.0, "s3": 5.0}


def mask_to_cell(d: dict[str, np.ndarray], cell: str, n: int | None = None
                 ) -> dict[str, np.ndarray]:
    """`d` with every cell type but `cell` replaced by all-NaN.

    This is what lets the shipped scorer and the shipped calibration be reused
    without modification: `score` skips a cell type whose finite rows are empty
    and returns S4 = 0 because no pair has three rows, and `fit_calibration`
    then searches lambda on this cell type's S3 alone.
    """
    if n is None:
        n = len(np.asarray(d[cell], float))
    out = {c: np.full(n, np.nan) for c in CELLS}
    out[cell] = np.asarray(d[cell], float).copy()
    return out


class SingleCellModel:
    """One cell type's heads, fitted on that cell type's labels only.

    Implements the `fit(X, y, groups) -> self` / `predict(X) -> dict` interface
    that `ires.cv.oof_predictions` expects, so the shipped grouped-CV machinery
    runs it unchanged. `y` is passed in as the full three-cell-type dict by that
    helper; every key but `self.cell` is ignored and never touched.
    """

    def __init__(self, cell: str, actives_weight: float = ACTIVES_WEIGHT,
                 hepa_classifier_weight: float = HEPA_CLASSIFIER_WEIGHT,
                 rank_targets: bool = RANK_TARGETS,
                 actives_stat_splits: int = 3) -> None:
        if cell not in CELLS:
            raise ValueError(f"unknown cell type {cell!r}; expected one of {CELLS}")
        self.cell = cell
        self.actives_weight = actives_weight
        self.hepa_classifier_weight = hepa_classifier_weight if cell == "hepa" else 0.0
        self.rank_targets = rank_targets
        # Borrowed purely to reuse the shipped out-of-fold standardisation for
        # the actives head; this instance is never fitted and never predicts.
        self._stats_host = IresModel(
            0.0, actives_weight, rank_targets=rank_targets,
            actives_stat_splits=actives_stat_splits)
        self.direct_: LGBMRegressor | None = None
        self.actives_: LGBMRegressor | None = None
        self.actives_stats_: tuple[float, float] = (0.0, 1.0)
        self.hepa_clf_: LGBMClassifier | None = None
        self.hepa_clf_stats_: tuple[float, float] = (0.0, 1.0)
        self.n_train_: int = 0
        self.n_actives_: int = 0

    def fit(self, X: pd.DataFrame, y: dict[str, np.ndarray],
            groups: np.ndarray | None = None) -> "SingleCellModel":
        t = np.asarray(y[self.cell], float)
        m = np.isfinite(t)
        self.n_train_ = int(m.sum())
        target = rank_gauss(t[m]) if self.rank_targets else t[m]
        self.direct_ = LGBMRegressor(**PARAMS).fit(
            X[m], target, sample_weight=_sample_weights(t[m]))

        if self.actives_weight > 0:
            ma = np.isfinite(t) & (t > 0)
            self.n_actives_ = int(ma.sum())
            w = _sample_weights(t[ma])
            at = rank_gauss(t[ma]) if self.rank_targets else t[ma]
            self.actives_ = LGBMRegressor(**ACTIVES_PARAMS).fit(X[ma], at, sample_weight=w)
            g = None if groups is None else np.asarray(groups)[ma]
            self.actives_stats_ = self._stats_host._actives_stats(
                X[ma], at, w, self.actives_, g, ACTIVES_PARAMS)

        if self.hepa_classifier_weight > 0:
            self.hepa_clf_ = LGBMClassifier(**HEPA_CLF_PARAMS).fit(
                X[m], (t[m] > 0).astype(int))
            lg = self._logit(X)
            self.hepa_clf_stats_ = (float(lg.mean()), float(lg.std()) or 1.0)
        return self

    def _logit(self, X: pd.DataFrame) -> np.ndarray:
        p = np.clip(self.hepa_clf_.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    def predict(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        """Returns the full dict shape the shipped helpers expect, with the two
        cell types this model was not trained for left as NaN -- not as a
        guess, and not as a copy of this cell type's number."""
        out = {c: np.full(len(X), np.nan) for c in CELLS}
        p = np.asarray(self.direct_.predict(X), float)
        if self.actives_ is not None:
            mu, sd = self.actives_stats_
            p = p + self.actives_weight * ((self.actives_.predict(X) - mu) / sd)
        if self.hepa_clf_ is not None:
            mu, sd = self.hepa_clf_stats_
            p = p + self.hepa_classifier_weight * ((self._logit(X) - mu) / sd)
        out[self.cell] = p
        return out


def bonus_points(detail: dict, cell: str) -> dict[str, float]:
    """Rescale one cell type's main-task block scores to the bonus's 3 each.

    The bonus says the metrics are the main task's, worth up to 3 points per
    block instead of 7 / 6 / 5, so each block is its main-task value times
    3/7, 3/6 and 3/5 -- the clipped ratio is identical, only the scale differs.
    """
    d = detail[cell]
    out = {k: BONUS_BLOCK_POINTS[k] * d[k] / MAIN_BLOCK_POINTS[k] for k in ("s1", "s2", "s3")}
    out["total"] = sum(out.values())
    return out
