"""Post-hoc calibration of log2 predictions, for block S3.

S3 compares our predictions against the constant predictor kappa_c on the true
actives. A raw regressor is far worse than that constant: it is fitted on a
mostly-inactive population, so on actives it predicts much too low and much too
spread (mtubes OOF: mean -0.79 vs true 0.85, sd 0.96 vs true 0.66).

The fix has to respect the other three blocks:

* a per-cell-type mean shift is invariant for S1, S2 and S4 (Spearman of a
  difference does not change when a constant is added to either term);
* a per-cell-type *scale* is NOT invariant for S4 -- it reweights the three
  cell types against each other. Measured on grouped-CV OOF, per-cell variance
  matching buys +0.72 on S3 and loses 2.59 on S4. A bad trade.
* a scale shared by all three cell types is invariant for S4 as well, because
  every predicted delta is multiplied by the same positive number.

So: shift each cell type onto kappa_c, shrink all of them by one shared lambda.
Measured gain +0.62 on S3 with S1, S2 and S4 bit-identical.

Because all three are bit-identical, lambda is a knob on S3 and on nothing else,
and `fit_calibration`'s search on `score().total` is a search on S3 alone -- it
is not trading blocks off against one another. `kappa_c` is likewise not a free
parameter: the leaflet defines K as the mean log2 activity of the *training*
actives and that reproduces exactly (0.8518/1.0658/0.6422), so the offset is
already the RMSE-optimal constant. Anchoring on a fold's own actives mean
instead loses 0.11-0.29.

The one remaining degree of freedom that keeps S4 bit-identical is to split
lambda in two -- one coefficient on the level shared by the three cell types,
another on the cell-varying remainder, since the level cancels out of every
pairwise delta. It was enumerated and it does not pay: the level does want the
larger coefficient (0.3 against 0.25 on 13 of 15 folds) and S3 rises +0.25 under
the leaflet constants, but S1 gives back the same amount, and the oracle fit of
the pair is worth +0.18/-0.05/+0.04 over the three partitions. Per-cell level
coefficients leak the level into the deltas and cost 1.64 on S4, the per-cell
scale trap in another guise. See notes/s3-calibration.md and
experiments/s3_calibration.py; S3 is bounded by the correlation among actives,
not by anything calibration can rearrange.
"""
from __future__ import annotations

import numpy as np

from .data import CELLS
from .scoring import LEAFLET_KAPPA, score

LAMBDA_GRID = (1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1, 0.05)


def apply_calibration(pred: dict[str, np.ndarray], centers: dict[str, float],
                      lam: float) -> dict[str, np.ndarray]:
    return {c: LEAFLET_KAPPA[c] + lam * (np.asarray(pred[c], float) - centers[c])
            for c in CELLS}


def fit_calibration(oof: dict[str, np.ndarray], y: dict[str, np.ndarray],
                    grid=LAMBDA_GRID) -> tuple[dict[str, float], float]:
    """Centers are the OOF mean over true actives; lambda is picked on total score."""
    centers = {}
    for c in CELLS:
        a = np.isfinite(y[c]) & (y[c] > 0) & np.isfinite(oof[c])
        centers[c] = float(np.asarray(oof[c])[a].mean())
    best_lam, best = 1.0, -np.inf
    for lam in grid:
        s = score(y, apply_calibration(oof, centers, lam)).total
        if s > best:
            best, best_lam = s, lam
    return centers, best_lam


def to_ratio(log2_pred: dict[str, np.ndarray], lo: float = 1e-6,
             hi: float = 1e6) -> dict[str, np.ndarray]:
    """Submission wants ratios, finite and strictly positive."""
    return {c: np.clip(np.exp2(np.clip(np.asarray(v, float), -20, 20)), lo, hi)
            for c, v in log2_pred.items()}
