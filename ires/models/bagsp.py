"""Step 3 of the plan: `struct` and `pooled` as ONE model, averaged over seeds.

Not a blend of two fitted models -- one model that takes `struct`'s input (the
ViennaRNA columns beside the tabular ones) and `pooled`'s head (a single
regression over the `mtubes`+`tcell` actives). The two ideas compose because
they touch different parts: one is what the model sees, the other is how the
actives head is organised. `pooled` and `shared` would NOT compose -- they are
two alternative versions of that same head.

This is the highest-ceiling candidate left, which is why it runs first of the
three. If it wins, the attribution between input and head is unresolved -- that
is what `bagstruct` and `bagpooled` are for, and for a submission decision it
does not matter anyway.
"""
from __future__ import annotations

from .bag import BaggedIresModel
from .pooled import PooledActivesModel

NEEDS_STRUCTURE = True


class BaggedStructPooledModel(BaggedIresModel):
    BASE = PooledActivesModel


MODEL = BaggedStructPooledModel
