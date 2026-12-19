"""Model: one LightGBM regressor per cell type on log2 activity, plus explicit
delta heads for the three cell-type pairs (block S4 is worth 21 points and
three independent regressions model it only by accident), plus an actives-only
head per cell type (block S2 is scored on true actives alone, and a regressor
fitted on a 12%-active population barely ranks inside that minority).

Rows with an unmeasured cell type are dropped for that cell type's model only --
never dropped from the frame, because the 88 rows missing hepa are not missing
at random: 59% of them are active in both other cell types versus 8% of
complete rows, so dropping them would remove a quarter of the mtubes and tcell
positives.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from ..data import CELLS
from ..scoring import R_LO
from ..seed import SEED

PAIRS = (("mtubes", "tcell"), ("mtubes", "hepa"), ("tcell", "hepa"))

PARAMS = dict(
    n_estimators=600,
    learning_rate=0.03,
    num_leaves=31,
    min_child_samples=25,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.6,
    reg_lambda=1.0,
    random_state=SEED,
    n_jobs=4,
    verbose=-1,
)


ACTIVES_PARAMS = {**PARAMS, "n_estimators": 300, "min_child_samples": 10}

# Rows whose measured log2 sits inside +/- R_LO are inside the assay's own noise
# floor (15 % RSD over n=3 replicates). Scoring still labels them active or not
# by the sign alone, so for 40 mtubes, 32 tcell and 167 hepa rows the label is
# close to a coin flip. Fitting them at full weight teaches the model that noise.
# Down-weighting is worth +0.47; the plateau is flat from 0.1 to 0.2, and
# dropping them outright is slightly worse (+0.22) than keeping them cheaply.
NOISE_BAND_WEIGHT = 0.2


def _sample_weights(target: np.ndarray) -> np.ndarray:
    w = np.ones(len(target))
    w[np.isfinite(target) & (np.abs(target) <= R_LO)] = NOISE_BAND_WEIGHT
    return w


@dataclass
class IresModel:
    """`delta_weight` blends the direct per-cell predictions with what the
    pairwise delta heads imply. `actives_weight` adds the standardised
    actives-only head on top. 0 disables either."""
    delta_weight: float = 0.0
    actives_weight: float = 0.0
    params: dict | None = None

    def __post_init__(self) -> None:
        self.params_ = {**PARAMS, **(self.params or {})}
        self.cell_models_: dict[str, LGBMRegressor] = {}
        self.delta_models_: dict[tuple[str, str], LGBMRegressor] = {}
        self.actives_models_: dict[str, LGBMRegressor] = {}
        # Standardisation fitted at training time, so a prediction never depends
        # on which other rows happen to be in the same benchmark file.
        self.actives_stats_: dict[str, tuple[float, float]] = {}

    def fit(self, X: pd.DataFrame, y: dict[str, np.ndarray]) -> "IresModel":
        for cell in CELLS:
            t = np.asarray(y[cell], float)
            m = np.isfinite(t)
            self.cell_models_[cell] = LGBMRegressor(**self.params_).fit(
                X[m], t[m], sample_weight=_sample_weights(t[m]))
        if self.delta_weight > 0:
            for a, b in PAIRS:
                ta, tb = np.asarray(y[a], float), np.asarray(y[b], float)
                m = np.isfinite(ta) & np.isfinite(tb)
                self.delta_models_[(a, b)] = LGBMRegressor(**self.params_).fit(X[m], (ta - tb)[m])
        if self.actives_weight > 0:
            for cell in CELLS:
                t = np.asarray(y[cell], float)
                m = np.isfinite(t) & (t > 0)
                mdl = LGBMRegressor(**{**ACTIVES_PARAMS, **(self.params or {})}).fit(
                    X[m], t[m], sample_weight=_sample_weights(t[m]))
                self.actives_models_[cell] = mdl
                raw = mdl.predict(X)
                self.actives_stats_[cell] = (float(raw.mean()), float(raw.std()) or 1.0)
        return self

    def predict(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        direct = {c: self.cell_models_[c].predict(X) for c in CELLS}
        if self.delta_weight <= 0:
            return self._add_actives(X, direct)
        # Reconcile: keep the mean level from the direct heads, but let the
        # delta heads set the spread between cell types.
        deltas = {p: self.delta_models_[p].predict(X) for p in PAIRS}
        level = np.mean([direct[c] for c in CELLS], axis=0)
        # Least-squares solution for offsets whose pairwise differences match
        # the predicted deltas and whose mean is zero.
        offs = {
            "mtubes": (deltas[("mtubes", "tcell")] + deltas[("mtubes", "hepa")]) / 3,
            "tcell": (-deltas[("mtubes", "tcell")] + deltas[("tcell", "hepa")]) / 3,
            "hepa": (-deltas[("mtubes", "hepa")] - deltas[("tcell", "hepa")]) / 3,
        }
        w = self.delta_weight
        out = {c: (1 - w) * direct[c] + w * (level + offs[c]) for c in CELLS}
        return self._add_actives(X, out)

    def _add_actives(self, X: pd.DataFrame, out: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        if self.actives_weight <= 0:
            return out
        for c in CELLS:
            mu, sd = self.actives_stats_[c]
            z = (self.actives_models_[c].predict(X) - mu) / sd
            out[c] = out[c] + self.actives_weight * z
        return out
