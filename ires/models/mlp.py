"""Model: `gbm`, but the actives-only heads for `mtubes` and `tcell` come from
one small network with a shared trunk and one linear head per cell type, instead
of two separate regressions. `hepa` keeps its LightGBM head.

What this attacks, and why it is not `pooled` again
---------------------------------------------------

The oracle table in `pooled.py` measures how well each cell type's true actives
are ordered by *another* cell type's true log2 -- knowledge no model has at test
time, so it bounds what any model could reach:

    ranking        our gbm   length   true mtubes   true tcell
    mtubes (207)     0.160    0.167             -        0.454
    tcell  (300)     0.349    0.360         0.611            -

A factor shared by `mtubes` and `tcell` orders the other's actives at 0.45-0.61
and we reach what `length` alone reaches. The information is there.

`pooled` went after it by stacking the two cell types' actives into one frame
with an indicator column: 507 rows, one mapping, and the head free to split on
the indicator wherever they differ. Measured: zero. The reason is mechanical --
gradient boosting has no representation to share. A tree that splits on the
indicator near the root *is* two models again, and nothing forces the structure
above that split to serve both targets.

A trunk forces it. Every `mtubes` row updates the same 107->32->16 weights that
produce the `tcell` prediction, so the trunk can only lower its loss by finding
structure both targets agree on. That is the mechanism the oracle says exists
and that stacking rows cannot express. The heads stay linear and tiny, so the
per-cell freedom is deliberately small.

Which cell type takes the trunk's output
----------------------------------------

The first run put the trunk's head on both cell types and scored 34.75 against
gbm's 36.02. The reason was not capacity: on one fold the trunk reached a train
rank of 0.96 and a held-out 0.055, and more epochs made the holdout strictly
worse. 507 rows do not support a 107->32->16 network.

Screening capacity and regularisation over two folds, against `length` on the
same held-out actives, separated the two cell types:

    length on those folds     mtubes +0.225    tcell +0.343
    trunk, best band          mtubes +0.25..+0.32   tcell +0.15..+0.31

`mtubes` clears `length` across a broad band -- hidden 8, 16 and (32,16), both
dropout settings, both weight decays -- and falls only where the epoch count
rises, which is where memorisation starts. `tcell` never clears it.

That asymmetry is the ordinary shape of multi-task transfer: it pays the
data-poor task out of the data-rich one. `mtubes` has 207 actives against
`tcell`'s 300. So `head_cells` defaults to `mtubes` alone -- `tcell`'s labels
still train the trunk, as the auxiliary task that makes the shared factor
learnable, and its own prediction stays with LightGBM.

Two folds are a screen, not a verdict: the numbers above chose what to test,
and `scripts/paired.py` against `gbm` over several seeds is what settles it.

Why only these two: `hepa`'s actives are ordered at -0.019 and -0.143 by the
other two, and gbm already reaches 0.526 there from features alone. Its signal
is its own, there are 895 of its actives against their 507, and in a shared
trunk it would dominate the gradient while sharing nothing. It stays on
LightGBM -- `trunk_cells` can be widened to all three, as a control.

Why a network at all, when every network here lost by 14 points: those were
*sequence* encoders (cnn, NT-500M, ERNIE-RNA) learning a representation from
scratch off 1686 rows. This one reads the same 107 engineered features gbm
reads, keeps gbm's level and delta heads untouched, and only replaces a head
that is itself fitted on 207 and 300 rows. S1 and S4 stay with the trees.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from ..data import CELLS
from ..seed import SEED
from .gbm import ACTIVES_PARAMS, IresModel, _sample_weights

#: Cell types sharing the trunk, per the oracle table above.
TRUNK = ("mtubes", "tcell")

#: Cell types that actually *take* the trunk's output. The rest keep LightGBM.
#: `tcell` trains the trunk and then does not use it -- see the asymmetry note.
HEADS = ("mtubes",)

HIDDEN = (8,)
EPOCHS = 50
LR = 3e-3
WEIGHT_DECAY = 1e-3
DROPOUT = 0.3


def _build_net(n_in: int, cells: tuple[str, ...], seed: int):
    """Trunk plus one linear head per cell type. Imported lazily: discovery
    reads filenames, but `--model gbm` must never pull torch into the
    submission path."""
    import torch
    from torch import nn

    torch.manual_seed(seed)

    class SharedTrunk(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            layers, prev = [], n_in
            for width in HIDDEN:
                layers += [nn.Linear(prev, width), nn.ReLU(), nn.Dropout(DROPOUT)]
                prev = width
            self.trunk = nn.Sequential(*layers)
            self.heads = nn.ModuleDict({c: nn.Linear(prev, 1) for c in cells})

        def forward(self, x):
            h = self.trunk(x)
            return {c: self.heads[c](h).squeeze(-1) for c in self.heads}

    return SharedTrunk()


@dataclass
class SharedTrunkActivesModel(IresModel):
    """`gbm` with a shared-trunk actives head over `trunk_cells`.

    Defaults match `GBM_DELTA_WEIGHT` / `GBM_ACTIVES_WEIGHT`: a discovered model
    is built with no configured defaults, and a silently different blend would
    make the comparison against `gbm` meaningless.
    """

    delta_weight: float = 0.6
    actives_weight: float = 0.4
    trunk_cells: tuple[str, ...] = TRUNK
    head_cells: tuple[str, ...] = HEADS
    epochs: int = EPOCHS
    seed: int = SEED

    def __post_init__(self) -> None:
        super().__post_init__()
        self.net_ = None
        self.out_range_: dict[str, tuple[float, float]] = {}
        self.feat_: list[str] = []
        self.mu_: np.ndarray = np.zeros(0)
        self.sd_: np.ndarray = np.ones(1)

    # -- input scaling -------------------------------------------------------
    # Trees are invariant to monotone rescaling of a column and a network is
    # not; the 107 features span raw counts and fractions. Fitted on the
    # training rows only, so a prediction never depends on which other rows
    # share a benchmark file.
    def _standardise(self, X: pd.DataFrame) -> np.ndarray:
        A = X[self.feat_].to_numpy(dtype=np.float32)
        return (A - self.mu_) / self.sd_

    def fit(self, X: pd.DataFrame, y: dict[str, np.ndarray]) -> "SharedTrunkActivesModel":
        import torch

        # Level and delta heads are unchanged; only the actives heads are
        # rebuilt here, so fit the rest through gbm with the blend switched off.
        saved, self.actives_weight = self.actives_weight, 0.0
        super().fit(X, y)
        self.actives_weight = saved
        if self.actives_weight <= 0:
            return self

        self.feat_ = list(X.columns)
        A = X[self.feat_].to_numpy(dtype=np.float32)
        self.mu_ = A.mean(axis=0)
        sd = A.std(axis=0)
        self.sd_ = np.where(sd > 0, sd, 1.0).astype(np.float32)

        cells = tuple(c for c in self.trunk_cells if c in CELLS)
        taken = tuple(c for c in self.head_cells if c in cells)
        Xs = torch.from_numpy(self._standardise(X))

        # One mask and one target vector per cell type: a row trains a head only
        # where that cell type is measured and active, but it trains the trunk
        # through whichever heads do claim it.
        targets, masks, weights = {}, {}, {}
        for cell in cells:
            t = np.asarray(y[cell], float)
            m = np.isfinite(t) & (t > 0)
            masks[cell] = torch.from_numpy(m)
            filled = np.where(m, t, 0.0).astype(np.float32)
            targets[cell] = torch.from_numpy(filled)
            w = np.zeros(len(t), dtype=np.float32)
            w[m] = _sample_weights(t[m])
            weights[cell] = torch.from_numpy(w)

        self.net_ = _build_net(len(self.feat_), cells, self.seed)
        opt = torch.optim.Adam(self.net_.parameters(), lr=LR,
                               weight_decay=WEIGHT_DECAY)
        self.net_.train()
        for _ in range(self.epochs):
            opt.zero_grad()
            pred = self.net_(Xs)
            # Each cell's term is averaged over its own actives, so the 300
            # tcell rows do not outvote the 207 mtubes rows in the trunk.
            loss = 0.0
            for cell in cells:
                m, w = masks[cell], weights[cell]
                se = w[m] * (pred[cell][m] - targets[cell][m]) ** 2
                loss = loss + se.sum() / w[m].sum()
            loss.backward()
            opt.step()

        self.net_.eval()
        with torch.no_grad():
            raw_all = {c: v.numpy() for c, v in self.net_(Xs).items()}
        # The net extrapolates violently on feature values it never saw: at 400
        # epochs its output reached 13.5 against true actives near 0.85, which
        # is what drove S3 to zero in every fold. Clamping to the range seen on
        # the training rows cannot reorder anything inside that range, so it
        # guards S1 and S3 without touching the rank S2 is scored on.
        self.out_range_ = {c: (float(v.min()), float(v.max()))
                           for c, v in raw_all.items()}
        for cell in taken:
            raw = raw_all[cell]
            self.actives_stats_[cell] = (float(raw.mean()), float(raw.std()) or 1.0)

        params = {**ACTIVES_PARAMS, **(self.params or {})}
        for cell in CELLS:                      # hepa, and anything the net does not serve
            if cell in taken:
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
        import torch

        with torch.no_grad():
            net_out = self.net_(torch.from_numpy(self._standardise(X)))
        taken = tuple(c for c in self.head_cells if c in net_out)
        for cell in CELLS:
            mu, sd = self.actives_stats_[cell]
            if cell in taken:
                lo, hi = self.out_range_[cell]
                raw = np.clip(net_out[cell].numpy(), lo, hi)
            else:
                raw = self.actives_models_[cell].predict(X)
            out[cell] = out[cell] + self.actives_weight * (raw - mu) / sd
        return out


MODEL = SharedTrunkActivesModel
