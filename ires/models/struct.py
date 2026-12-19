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

**Measured: zero.** Paired against `gbm` over 5 folds and 3 seeds,
-0.087 +/- 0.315, better in 6 of 15. Pooled 35.90 against 36.02, and the rank
among actives barely moves: 0.160 -> 0.172, 0.349 -> 0.354, 0.526 -> 0.520.

The interesting part is not the mean. The spread of the differences is 1.219,
nearly twice what the shared-correction experiment produced, and the sign is
consistent *per fold* across every seed -- fold 0 gives +1.53, +1.91, +1.79 and
fold 2 gives -1.56, -1.98, -1.53. So the trees are not ignoring these columns;
they split on them hard, and what they learn from them does not carry to other
sequences. Twenty-two columns added to 107 on 1686 rows, with the same shape of
outcome as concatenating language-model embeddings (33.08 -> 32.02).

That closes the last category of input we had not tried. Composition, row
count, pretrained representations in two domains, and now thermodynamic shape:
none of them ranks strength among actives.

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
