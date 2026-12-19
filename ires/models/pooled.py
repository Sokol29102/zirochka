"""Model: `gbm`, but the actives-only heads for `mtubes` and `tcell` are fitted
as one pooled regression instead of two separate ones. `hepa` keeps its own.

Why these two and not all three. Measured on the training rows, ranking each
cell type's *true actives* by another cell type's *true* log2 -- an oracle that
knows at test time what we never will, so it bounds what any model could reach:

    ranking            our gbm   length   true mtubes   true tcell   true hepa
    mtubes (207)         0.160    0.167             -        0.454       0.201
    tcell  (300)         0.349    0.360         0.611            -       0.091
    hepa   (895)         0.526   -0.042        -0.019       -0.143           -

Two facts come out of that table.

1. `mtubes` and `tcell` share a strong latent factor: knowing one orders the
   other's actives at 0.45-0.61, while we reach 0.160 and 0.349 -- which is
   what `length` alone reaches. The information exists and we are not getting
   it. It is not length in disguise: if length drove both, the cross term would
   be around 0.167 * 0.360 = 0.06, not 0.45.
2. `hepa` shares nothing with either (-0.019, -0.143), and `length` tells
   nothing about it (-0.042), yet gbm reaches 0.526 from features alone. Its
   signal is its own. Pooling it in can only dilute.

So the actives head for `mtubes` is fitted on 207 rows to learn a factor that
`tcell`'s 300 actives are also evidence for. Pooling them is 507 rows for one
shared mapping, with a cell-indicator column left in so the head can still
separate them where they differ.

What this does *not* claim to fix: scarcity is only part of the gap. Masking
`hepa` down to 207 supervised actives costs it 0.526 -> 0.37/0.43/0.43 over
three draws, so volume is worth about 0.12 of rank -- real, but far short of
the 0.16-vs-0.41 difference that remains. The rest is a mapping we cannot
learn from 1686 rows at all; that is what external data is for, not this file.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from ..data import CELLS
from .gbm import ACTIVES_PARAMS, IresModel, _sample_weights

#: The cell types whose actives heads are fitted together, per the table above.
POOL = ("mtubes", "tcell")

#: Column appended to the pooled frame so one head can still tell them apart.
INDICATOR = "__pooled_cell"


@dataclass
class PooledActivesModel(IresModel):
    """`gbm` with a pooled `mtubes`+`tcell` actives head.

    Defaults match `ires.models.GBM_DELTA_WEIGHT` / `GBM_ACTIVES_WEIGHT`,
    because a discovered model is built with no configured defaults and a
    silently different blend would make the comparison against `gbm`
    meaningless.
    """

    delta_weight: float = 0.6
    actives_weight: float = 0.4
    pool: tuple[str, ...] = POOL

    def __post_init__(self) -> None:
        super().__post_init__()
        self.pooled_model_: LGBMRegressor | None = None
        self.pool_index_: dict[str, int] = {c: i for i, c in enumerate(self.pool)}

    def _with_indicator(self, X: pd.DataFrame, cell: str) -> pd.DataFrame:
        out = X.copy()
        out[INDICATOR] = self.pool_index_[cell]
        return out

    def fit(self, X: pd.DataFrame, y: dict[str, np.ndarray]) -> "PooledActivesModel":
        # The level heads and the delta heads are unchanged; only the actives
        # heads are rebuilt below, so fit the rest through gbm first.
        saved, self.actives_weight = self.actives_weight, 0.0
        super().fit(X, y)
        self.actives_weight = saved
        if self.actives_weight <= 0:
            return self

        frames, targets, weights = [], [], []
        for cell in self.pool:
            t = np.asarray(y[cell], float)
            m = np.isfinite(t) & (t > 0)
            frames.append(self._with_indicator(X[m], cell))
            targets.append(t[m])
            weights.append(_sample_weights(t[m]))
        params = {**ACTIVES_PARAMS, **(self.params or {})}
        self.pooled_model_ = LGBMRegressor(**params).fit(
            pd.concat(frames, ignore_index=True),
            np.concatenate(targets),
            sample_weight=np.concatenate(weights),
        )
        # Standardised on the training rows, as in gbm: a prediction must not
        # depend on which other rows share the benchmark file.
        for cell in self.pool:
            raw = self.pooled_model_.predict(self._with_indicator(X, cell))
            self.actives_stats_[cell] = (float(raw.mean()), float(raw.std()) or 1.0)

        for cell in CELLS:                      # hepa, and anything not pooled
            if cell in self.pool_index_:
                continue
            t = np.asarray(y[cell], float)
            m = np.isfinite(t) & (t > 0)
            mdl = LGBMRegressor(**params).fit(
                X[m], t[m], sample_weight=_sample_weights(t[m]))
            self.actives_models_[cell] = mdl
            raw = mdl.predict(X)
            self.actives_stats_[cell] = (float(raw.mean()), float(raw.std()) or 1.0)
        return self

    def _add_actives(self, X: pd.DataFrame, out: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        if self.actives_weight <= 0:
            return out
        for cell in CELLS:
            mu, sd = self.actives_stats_[cell]
            if cell in self.pool_index_:
                raw = self.pooled_model_.predict(self._with_indicator(X, cell))
            else:
                raw = self.actives_models_[cell].predict(X)
            out[cell] = out[cell] + self.actives_weight * (raw - mu) / sd
        return out


MODEL = PooledActivesModel
