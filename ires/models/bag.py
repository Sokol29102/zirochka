"""Model: `gbm`, fitted `N_MODELS` times under different LightGBM seeds, with
the log2 predictions averaged row by row.

Why this exists, and why it is not just another experiment
----------------------------------------------------------

Every other model in this package is a hypothesis about where IRES activity
comes from, and all of them have been measured and lost. This one is not a
hypothesis. It removes a noise source we are currently adding to the
submission with our own hands.

`gbm` scores 36.02 / 36.29 / 35.90 on three LightGBM seeds -- a range of 0.4
points from nothing but the model's internal randomness, on fixed data and
fixed folds. Whatever we submit on Sunday is one draw from that range, chosen
by nothing. The benchmark then adds its own +/-1 to 1.5 from which 430 rows it
happens to contain (our own five folds spread 34.20 to 36.35 on the same
data), and that part we cannot touch. This part we can: average the
predictions of several seeds and the model's own contribution to the spread
falls by roughly sqrt(N).

The distinction that matters here, because it is easy to collapse the two:

  * taking a change that measured zero and hoping it lands well on the test
    set -- expected gain exactly zero, because that is what zero means, and
    real added variance. A bad trade.
  * narrowing our own spread -- one shot, no feedback, no second submission.
    Worth more than the +0.3 we spent the evening chasing.

How to read the paired result
-----------------------------

    PYTHONPATH=. python scripts/paired.py data/<train>.tsv --a gbm --b bag --seeds 3

The expected mean difference is small and positive: averaging correlated
regressors mostly cancels variance that was already cheap. **A result near
+0.1 is a reason to adopt this, not to reject it.** The case for it is made
before the measurement, by the 0.4-point seed range; the paired run is here to
catch a bug or a real regression, not to justify the idea. The one outcome
that rejects it is a clear negative beyond its own error bars.

Note on what `--seeds` means in that command. `scripts/paired.py` overrides
`random_state`, which for this model sets the *base* of its seed block rather
than a single seed. Base `s` fits seeds `s, s+1000, ..., s+1000*(N-1)`, so
consecutive bases give disjoint blocks and three bases really are three
independent ensembles -- not three overlapping ones that would share most of
their members and understate the error bars.

Averaging happens in log2 space, before `ires.calibrate`, which is the space
the heads predict in and the space the scoring's RMSE block is defined in.
Cost is linear: `N_MODELS` times a `gbm` fit, nothing cached, nothing shared.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data import CELLS
from ..seed import SEED
from .gbm import IresModel
from . import GBM_ACTIVES_WEIGHT, GBM_DELTA_WEIGHT

#: How many seeds to average. 5 cuts the model's own spread to ~45% of one
#: seed's; 10 would reach ~32% for twice the fit time, which Sunday's 45-minute
#: inference budget does not have room for.
N_MODELS = 5

#: Stride between seeds in a block. Large enough that `base` and `base + 1`
#: produce disjoint blocks, so a multi-seed paired run compares independent
#: ensembles.
SEED_STRIDE = 1000


class BaggedIresModel:
    """`BASE` averaged over `n_models` LightGBM seeds.

    Subclass and override `BASE` to bag a different head -- see `bagsp.py`.
    Every candidate takes the same `(delta_weight, actives_weight, params)`
    constructor, so no subclass needs to touch `fit` or `predict`.

    Defaults match `ires.models.build("gbm")` exactly -- `delta_weight` 0.6 and
    `actives_weight` 0.4 -- so a paired run against `gbm` measures the
    averaging and nothing else. Getting this wrong would silently compare two
    different configurations and credit the difference to bagging.
    """

    #: The model each member is an instance of. Overridden by subclasses.
    BASE = IresModel

    def __init__(self, n_models: int = N_MODELS,
                 delta_weight: float = GBM_DELTA_WEIGHT,
                 actives_weight: float = GBM_ACTIVES_WEIGHT,
                 params: dict | None = None) -> None:
        self.n_models = int(n_models)
        self.delta_weight = delta_weight
        self.actives_weight = actives_weight
        self.params = params
        # `paired.py` passes the seed as params["random_state"]; treat it as the
        # base of this ensemble's block rather than as one fixed seed.
        base = (params or {}).get("random_state", SEED)
        self.seeds_ = [int(base) + SEED_STRIDE * i for i in range(self.n_models)]
        self.members_: list[IresModel] = []

    def fit(self, X: pd.DataFrame, y: dict[str, np.ndarray]) -> "BaggedIresModel":
        rest = {k: v for k, v in (self.params or {}).items() if k != "random_state"}
        base = type(self).BASE
        self.members_ = [
            base(delta_weight=self.delta_weight,
                 actives_weight=self.actives_weight,
                 params={**rest, "random_state": s}).fit(X, y)
            for s in self.seeds_
        ]
        return self

    def predict(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        preds = [m.predict(X) for m in self.members_]
        return {c: np.mean([p[c] for p in preds], axis=0) for c in CELLS}


MODEL = BaggedIresModel
