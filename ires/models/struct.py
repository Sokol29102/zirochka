"""Model: `gbm` unchanged, fed the ViennaRNA columns alongside the 107 tabular
ones. The experiment is the input, not the model.

Keeping the estimator identical is the whole point. Every comparison tonight
confounded two things at once until it was forced not to; here the trees, the
blend weights, the seeds and the calibration are byte-for-byte `gbm`, so a
difference against it is attributable to the 22 new columns and to nothing
else. Measure with `scripts/paired.py --a gbm --b struct`, not by reading two
pooled totals.

What the columns are for, and why they are the last untested idea: see
`ires/structure.py`. In one line -- every feature we have, and the Nucleotide
Transformer embeddings too, is composition and local context, and all of them
rank the actives of `mtubes` and `tcell` no better than `length` alone. Whether
two positions 400 nt apart pair is not composition.

`NEEDS_STRUCTURE` keeps the dependency off every other path: `gbm` still runs,
and still submits, on a machine with no ViennaRNA installed.
"""
from __future__ import annotations

from ..models import GBM_ACTIVES_WEIGHT, GBM_DELTA_WEIGHT
from .gbm import IresModel

NEEDS_STRUCTURE = True


class StructModel(IresModel):
    """`IresModel` with gbm's configured defaults, so `--model struct` and
    `--model gbm` differ only in the frame they are handed."""

    def __init__(self, delta_weight: float = GBM_DELTA_WEIGHT,
                 actives_weight: float = GBM_ACTIVES_WEIGHT, params: dict | None = None):
        super().__init__(delta_weight=delta_weight,
                         actives_weight=actives_weight, params=params)


MODEL = StructModel
