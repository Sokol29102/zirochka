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
"""
from __future__ import annotations

import numpy as np

from .data import CELLS
from .scoring import BONUS_POINTS, LEAFLET_KAPPA, score

LAMBDA_GRID = (1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1, 0.05)


def apply_calibration(pred: dict[str, np.ndarray], centers: dict[str, float],
                      lam: float | dict[str, float],
                      cells: tuple[str, ...] | None = None) -> dict[str, np.ndarray]:
    """`lam` is one shared number for the full task, or a per-cell dict, which
    is only sound when S4 is not being scored -- see the module docstring."""
    cells = tuple(cells) if cells is not None else CELLS
    lam_of = (lambda c: float(lam[c])) if isinstance(lam, dict) else (lambda c: float(lam))
    return {c: LEAFLET_KAPPA[c] + lam_of(c) * (np.asarray(pred[c], float) - centers[c])
            for c in cells}


def fit_calibration(oof: dict[str, np.ndarray], y: dict[str, np.ndarray],
                    grid=LAMBDA_GRID,
                    cells: tuple[str, ...] | None = None,
                    points: tuple[float, float, float] | None = None
                    ) -> tuple[dict[str, float], float]:
    """Centers are the OOF mean over true actives; lambda is picked on total score.

    `points` matters here and is not presentation: lambda is chosen by maximising
    the total, so the weights decide the trade between S3 (which lambda moves)
    and S1/S2 (which it does not). Scoring the bonus on the main task's 7/6/5
    can therefore pick a different lambda than the 3/3/3 it is really paid on."""
    cells = tuple(cells) if cells is not None else CELLS
    centers = {}
    for c in cells:
        a = np.isfinite(y[c]) & (y[c] > 0) & np.isfinite(oof[c])
        centers[c] = float(np.asarray(oof[c])[a].mean())
    best_lam, best = 1.0, -np.inf
    for lam in grid:
        s = score(y, apply_calibration(oof, centers, lam, cells),
                  cells=cells, points=points).total
        if s > best:
            best, best_lam = s, lam
    return centers, best_lam


# One cell type at a time, S4 is not scored, so the constraint that forced a
# single shared lambda is gone and each cell may take its own -- and may stretch
# as well as shrink, which the shared grid never allowed because stretching one
# cell type reweights it against the other two.
SINGLE_CELL_LAMBDA_GRID = tuple(round(x, 2) for x in np.arange(0.05, 1.55, 0.05))


def fit_single_cell_calibration(oof: dict[str, np.ndarray], y: dict[str, np.ndarray],
                                cell: str, grid=SINGLE_CELL_LAMBDA_GRID
                                ) -> tuple[dict[str, float], dict[str, float]]:
    """Calibration for the bonus specialist: shift onto kappa_c, then pick the
    scale on this cell type's three blocks alone. Returns (centers, lambdas) in
    the per-cell form `apply_calibration` accepts."""
    centers, lam = fit_calibration(oof, y, grid=grid, cells=(cell,),
                                   points=BONUS_POINTS)
    return centers, {cell: lam}


def to_ratio(log2_pred: dict[str, np.ndarray], lo: float = 1e-6,
             hi: float = 1e6) -> dict[str, np.ndarray]:
    """Submission wants ratios, finite and strictly positive."""
    return {c: np.clip(np.exp2(np.clip(np.asarray(v, float), -20, 20)), lo, hi)
            for c, v in log2_pred.items()}
