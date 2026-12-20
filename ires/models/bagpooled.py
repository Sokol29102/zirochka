"""Step 2 of the plan: `pooled` re-measured as an ensemble, against `bag`.

`pooled` fits one regression over the `mtubes`+`tcell` actives together (507
rows instead of 207 and 300) and scored 36.36 against gbm's 36.02 -- read as
zero at the time, because a single seed moves the total by 0.4 on its own.

With both sides averaged over five seeds that 0.4 is gone, so a difference of
+0.3 becomes readable if it is real. This is the same re-measurement as
`bagstruct`, on the other of the two surviving ideas.
"""
from __future__ import annotations

from .bag import BaggedIresModel
from .pooled import PooledActivesModel


class BaggedPooledModel(BaggedIresModel):
    BASE = PooledActivesModel


MODEL = BaggedPooledModel
