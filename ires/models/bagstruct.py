"""Step 2 of the plan: `struct` re-measured as an ensemble, against `bag`.

`struct` lost to `gbm` by 0.09 +/- 0.32 -- but its spread of paired differences
was 1.219, about twice every other candidate's, and the sign was stable *by
fold* rather than by seed (fold 0 gave +1.53/+1.91/+1.79, fold 2 gave
-1.56/-1.98/-1.53). That is the signature of a measurement too noisy to read,
not of a model that does nothing: the trees do split on the ViennaRNA columns,
and what they learn simply does not transfer between folds.

Averaging five seeds removes noise from *both* sides of the comparison, so the
instrument gets sharper. Of the seven measured zeros, `struct` is the one most
likely to have been a false negative, which is why it is re-run first.
"""
from __future__ import annotations

from .bag import BaggedIresModel
from .gbm import IresModel

#: Same input as `struct`: the tabular columns plus `ires.structure`.
NEEDS_STRUCTURE = True


class BaggedStructModel(BaggedIresModel):
    BASE = IresModel


MODEL = BaggedStructModel
