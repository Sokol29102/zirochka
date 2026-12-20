"""Model: `gbm`, but the actives-only correction is one score added to several
cell types *equally* instead of a separate score per cell type.

The trade this is attacking, measured on `gbm` by sweeping `actives_weight`:

    actives_weight   S1      S2     S3     S4       total
    0.0             13.12   4.85   0.59   16.03     34.59
    0.4             12.97   6.21   1.19   15.64     36.02   <- configured
    0.8             12.63   6.76   1.50   14.56     35.45

The actives head is worth +1.43, and it keeps buying S2 and S3 as the weight
rises -- but S4 falls faster, so the knob is pinned at a compromise. The reason
is mechanical: `gbm` adds a *different* standardised correction to each cell
type, and S4 scores the rank of pairwise differences, which those corrections
move.

Adding the *same* per-row value to two cell types leaves their difference
algebraically unchanged, so that pair's S4 term is bit-identical while both
columns get reordered. With three cell types only one of the three pairs can be
protected this way: a correction given to `mtubes` and `tcell` cancels in
`mtubes - tcell` and shifts `mtubes - hepa` and `tcell - hepa` by the same
amount. Giving it to all three protects every pair -- at the price of pushing an
`mtubes`/`tcell` score into `hepa`, which `scripts/diagnose.py --only oracle`
measures as uninformative for `hepa` (-0.019 and -0.143 among its actives).

So `shared_cells` is the experiment, not a setting with a known answer:

    "pool"  correction from mtubes+tcell actives, applied to those two only
    "all"   the same correction applied to all three
    "none"  falls back to gbm's per-cell behaviour, as a control

**Measured, and it does not clear the floor.** Swept against the 36.02 baseline:

    variant          S1      S2     S3     S4    total   rho m/t/h
    none  w=0.4    12.97   6.21   1.19  15.64   36.02   0.160/0.349/0.526
    pool  w=0.6    12.92   6.41   1.28  15.70   36.32   0.188/0.347/0.534
    pool  w=0.8    12.79   6.61   1.40  15.42   36.22   0.194/0.369/0.538
    pool  w=1.0    12.63   6.76   1.49  15.09   35.97   0.206/0.381/0.540
    all   w=0.4    12.82   4.75   0.59  16.03   34.19   0.177/0.318/0.297
    all   w=0.8    12.34   4.59   0.55  16.03   33.50   0.194/0.369/0.201

Best is +0.30 at `pool w=0.6`, inside the 0.71 noise floor. Two things in that
table are worth keeping anyway.

The algebra holds exactly: under "all", S4 reads 16.03 at both weights -- the
same value the knob gives at `actives_weight=0`. Every pairwise difference is
untouched, as predicted. It buys nothing because the correction is an
mtubes/tcell score and `hepa` is ruined by it, 0.526 -> 0.297 -> 0.201.

Paired against `gbm` on identical folds (`scripts/paired.py`, 5 folds x 3
seeds), which is the test that settles it:

    actives_weight 0.4    +0.222 +/- 0.168, positive in 8 of 15
    actives_weight 0.6    +0.193 +/- 0.206, positive in 7 of 15

Zero at both. Note which way round they come out: 0.6 is the better of the two
on the pooled score (36.32 against 36.22) and the worse of the two when paired.
That is what picking a weight on the same cross-validation you then measure on
looks like -- it improves the number, not the model. Folds 0 and 2 are positive
on every seed and folds 1 and 4 negative on every seed, so the variation is in
which rows a fold holds, not in the model being better.

Under "pool", `mtubes` rank rises monotonically with the weight, 0.160 ->
0.206, which is the best `mtubes` number measured on this feature set. S4 pays
for all of it. That is the shape of every result here: we are moving the same
information between blocks, not adding any.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from ..data import CELLS
from .gbm import ACTIVES_PARAMS, IresModel, _sample_weights

#: Cell types whose actives supply the shared correction. See the oracle table.
SOURCE = ("mtubes", "tcell")


@dataclass
class SharedActivesModel(IresModel):
    """`gbm` with one shared actives correction.

    `actives_weight` keeps its meaning -- the strength of the correction -- so
    sweeping it compares directly against the table above.
    """

    delta_weight: float = 0.6
    actives_weight: float = 0.4
    shared_cells: str = "pool"
    source: tuple[str, ...] = SOURCE

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.shared_cells not in ("pool", "all", "none"):
            raise ValueError(f"shared_cells must be pool|all|none, got {self.shared_cells!r}")
        self.shared_model_: LGBMRegressor | None = None
        self.shared_stats_: tuple[float, float] = (0.0, 1.0)

    def _targets(self) -> tuple[str, ...]:
        """Cell types that receive the shared correction."""
        if self.shared_cells == "all":
            return CELLS
        return self.source

    def fit(self, X: pd.DataFrame, y: dict[str, np.ndarray]) -> "SharedActivesModel":
        if self.shared_cells == "none":
            return super().fit(X, y)

        # Level and delta heads are gbm's; only the actives correction differs.
        saved, self.actives_weight = self.actives_weight, 0.0
        super().fit(X, y)
        self.actives_weight = saved
        if self.actives_weight <= 0:
            return self

        # One regression over the union of the source cells' actives. The
        # target is z-scored *within* each cell type, because the point is the
        # common ordering among actives, not the cells' different levels --
        # pooling raw log2 would let the cell with the higher kappa dominate.
        frames, targets, weights = [], [], []
        for cell in self.source:
            t = np.asarray(y[cell], float)
            m = np.isfinite(t) & (t > 0)
            vals = t[m]
            sd = float(vals.std()) or 1.0
            frames.append(X[m])
            targets.append((vals - vals.mean()) / sd)
            weights.append(_sample_weights(vals))
        params = {**ACTIVES_PARAMS, **(self.params or {})}
        self.shared_model_ = LGBMRegressor(**params).fit(
            pd.concat(frames, ignore_index=True),
            np.concatenate(targets),
            sample_weight=np.concatenate(weights),
        )
        raw = self.shared_model_.predict(X)
        self.shared_stats_ = (float(raw.mean()), float(raw.std()) or 1.0)

        # A cell type outside `_targets()` must keep gbm's own per-cell head.
        # Dropping it instead cost `hepa` 0.526 -> 0.462 of rank in the first
        # sweep -- a measurement of a bug, not of the idea being tested.
        for cell in CELLS:
            if cell in self._targets():
                continue
            t = np.asarray(y[cell], float)
            m = np.isfinite(t) & (t > 0)
            mdl = LGBMRegressor(**params).fit(
                X[m], t[m], sample_weight=_sample_weights(t[m]))
            self.actives_models_[cell] = mdl
            own = mdl.predict(X)
            self.actives_stats_[cell] = (float(own.mean()), float(own.std()) or 1.0)
        return self

    def _add_actives(self, X: pd.DataFrame, out: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        if self.shared_cells == "none":
            return super()._add_actives(X, out)
        if self.actives_weight <= 0:
            return out
        mu, sd = self.shared_stats_
        z = (self.shared_model_.predict(X) - mu) / sd
        targets = self._targets()
        for cell in CELLS:
            if cell in targets:
                out[cell] = out[cell] + self.actives_weight * z
            else:
                own_mu, own_sd = self.actives_stats_[cell]
                own = (self.actives_models_[cell].predict(X) - own_mu) / own_sd
                out[cell] = out[cell] + self.actives_weight * own
        return out


MODEL = SharedActivesModel
