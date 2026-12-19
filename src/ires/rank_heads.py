"""`IresModel` with some of its heads refitted under a pairwise ranking loss.

Deliberately a subclass that runs after `IresModel.fit`, not an edit to
`model.py`: that file is being worked on in parallel (hepatocyte heads and a
fix in `_actives_stats`), and an experiment that only adds a file cannot
conflict with it. The cost is that the heads being replaced are fitted twice,
which only matters to the clock.

Which head is swapped is the whole experiment:

* `rank_actives` -- the actives-only heads. They enter the prediction as a
  standardised z-score, so their scale is free and a ranking loss costs
  nothing elsewhere. This is the cleanest match to block S2 (18 pts), the
  weakest block.
* `rank_deltas`  -- the three delta heads. Block S4 (21 pts) reads only the
  rank of the predicted delta, but the reconciliation in `predict` mixes the
  delta heads with the direct heads by value, so the head is mapped back onto
  the delta target's own mean and sd.
* `rank_cells`   -- the per-cell-type heads. Block S3 reads their value, so
  the same affine map applies; it is monotone, hence invariant for S1, S2
  and S4.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from .data import CELLS
from .model import PAIRS, IresModel, _delta_weights, _sample_weights, rank_gauss
from .objectives import composite_objective, pairwise_rank_objective
from .seed import SEED


def affine_to(raw: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    """Shift/scale that puts a ranking head's arbitrary score into target units.

    Returns (a, b) for `a + b * raw`. Monotone, so every rank-only block is
    untouched; it exists so that block S3, the delta reconciliation and the
    calibration step see log2-like numbers instead of RankNet logits.
    """
    sd = float(np.std(raw)) or 1.0
    b = (float(np.std(target)) or 1.0) / sd
    return float(np.mean(target)) - b * float(np.mean(raw)), b


@dataclass
class RankIresModel(IresModel):
    rank_actives: str | None = None
    rank_deltas: str | None = None
    rank_cells: str | None = None
    sigma: float = 1.0
    #: With `rank_cells="composite"`, the weight of the squared-error term on
    #: the actives relative to the pairwise terms.
    composite_level: float = 1.0
    #: Fit the cell heads on the raw log2 target even when `rank_targets` is
    #: set. The composite objective's squared-error term is the only thing
    #: aiming at S3, and S3 is an RMSE in log2 units: on a rank-gaussian target
    #: that term fits the wrong quantity. The pairwise terms do not care, since
    #: the rank transform is monotone.
    rank_cells_raw: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        self.rank_affine_: dict[str, tuple[float, float]] = {}

    # -- fitting -----------------------------------------------------------
    def _fit_rank(self, X: pd.DataFrame, target: np.ndarray, weighting: str,
                  params: dict, sample_weight: np.ndarray | None,
                  labels: np.ndarray | None = None) -> LGBMRegressor:
        if weighting == "composite":
            obj = composite_objective(target, labels, w_level=self.composite_level,
                                      sigma=self.sigma, sample_weight=sample_weight)
        else:
            obj = pairwise_rank_objective(target, weighting, self.sigma,
                                          sample_weight, labels)
        p = {**params, "objective": obj}
        # `sample_weight` is already inside the pair weights; passing it again
        # would square it.
        return LGBMRegressor(**p).fit(X, target)

    def fit(self, X: pd.DataFrame, y: dict[str, np.ndarray]) -> "RankIresModel":
        super().fit(X, y)
        if self.rank_cells:
            for cell in CELLS:
                t = np.asarray(y[cell], float)
                m = np.isfinite(t)
                ranked = self.rank_targets and not self.rank_cells_raw
                target = rank_gauss(t[m]) if ranked else t[m]
                mdl = self._fit_rank(X[m], target, self.rank_cells,
                                     self.params_, _sample_weights(t[m]),
                                     labels=t[m] > 0)
                self.cell_models_[cell] = mdl
                self.rank_affine_[cell] = affine_to(mdl.predict(X[m]), target)
        if self.rank_deltas and self.delta_weight > 0:
            for a, b in PAIRS:
                ta, tb = np.asarray(y[a], float), np.asarray(y[b], float)
                m = np.isfinite(ta) & np.isfinite(tb)
                d = (ta - tb)[m]
                target = rank_gauss(d) if self.rank_targets else d
                mdl = self._fit_rank(X[m], target, self.rank_deltas,
                                     self.params_, _delta_weights(d))
                self.delta_models_[(a, b)] = mdl
                self.rank_affine_[f"delta_{a}_{b}"] = affine_to(mdl.predict(X[m]), target)
        if self.rank_actives and self.actives_weight > 0:
            for cell in CELLS:
                t = np.asarray(y[cell], float)
                m = np.isfinite(t) & (t > 0)
                w = _sample_weights(t[m])
                target = rank_gauss(t[m]) if self.rank_targets else t[m]
                self.actives_models_[cell] = self._fit_rank(
                    X[m], target, self.rank_actives, self.actives_params_, w)
                # The z-score the prediction adds is standardised out of fold,
                # for the reason `model._actives_stats` gives: in-sample
                # predictions overstate the spread, and then the weight chosen
                # here sits on a different scale at benchmark time.
                self.actives_stats_[cell] = self._rank_actives_stats(
                    X[m], target, w)
        return self

    def _rank_actives_stats(self, X: pd.DataFrame, target: np.ndarray,
                            w: np.ndarray) -> tuple[float, float]:
        k = max(2, int(self.actives_stat_splits))
        n = len(target)
        if self.actives_stat_splits < 2 or n < 3 * k:
            raw = self.actives_models_[CELLS[0]].predict(X)
            return float(raw.mean()), float(raw.std()) or 1.0
        rng = np.random.RandomState(self.params_.get("random_state", SEED))
        order = rng.permutation(n)
        preds = np.empty(n)
        for f in range(k):
            te = order[f::k]
            tr = np.concatenate([order[j::k] for j in range(k) if j != f])
            sub = self._fit_rank(X.iloc[tr], target[tr], self.rank_actives,
                                 self.actives_params_, w[tr])
            preds[te] = sub.predict(X.iloc[te])
        return float(preds.mean()), float(preds.std()) or 1.0

    # -- prediction --------------------------------------------------------
    def predict(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        if not (self.rank_cells or self.rank_deltas):
            return super().predict(X)
        # Put the ranking heads back into log2 units before `IresModel.predict`
        # mixes them by value, by wrapping each head's predict in its affine.
        originals = []
        try:
            for cell in CELLS:
                if self.rank_cells:
                    originals.append(self._wrap(self.cell_models_[cell],
                                                self.rank_affine_[cell]))
            for a, b in PAIRS:
                if self.rank_deltas and (a, b) in self.delta_models_:
                    originals.append(self._wrap(self.delta_models_[(a, b)],
                                                self.rank_affine_[f"delta_{a}_{b}"]))
            return super().predict(X)
        finally:
            for mdl, fn in originals:
                mdl.predict = fn

    @staticmethod
    def _wrap(mdl, affine: tuple[float, float]):
        a, b = affine
        original = mdl.predict
        mdl.predict = lambda X, _o=original, _a=a, _b=b: _a + _b * _o(X)
        return mdl, original
