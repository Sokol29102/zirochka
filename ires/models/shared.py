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

`MODEL` defaults to "pool". Whether either beats the 0.71-point noise floor is
what the run decides; nothing in the reasoning above guarantees it does.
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
        return self

    def _add_actives(self, X: pd.DataFrame, out: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        if self.shared_cells == "none":
            return super()._add_actives(X, out)
        if self.actives_weight <= 0:
            return out
        mu, sd = self.shared_stats_
        z = (self.shared_model_.predict(X) - mu) / sd
        for cell in self._targets():
            out[cell] = out[cell] + self.actives_weight * z
        return out


MODEL = SharedActivesModel
