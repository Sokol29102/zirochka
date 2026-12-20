"""The organizers' scoring, reimplemented from Submission/scoring_leaflet.pdf.

Blocks: S1 adjusted AUPRC (21), S2 Spearman on true actives (18),
S3 double-capped log2 RMSE on true actives (15), S4 cell-type discrimination (21).

One deliberate difference from the leaflet, for LOCAL use only: `r_hi`.
The leaflet's R_hi was computed on the benchmark actives and is tighter than
anything we can reproduce from the training split (leaflet 0.4911/0.6976/0.3858
vs 0.6614/0.7677/0.4345 from training actives). Scoring a local fold with the
leaflet constants therefore reports a flat 0 on S3 and tells us nothing. Pass
`r_hi="fold"` to recompute it on the fold being scored; pass `r_hi="leaflet"`
only when you want the pessimistic official-constant number.

Universal in three senses, because the same scorer has to serve four jobs --
grouped CV, a frozen-model check, the bonus single-cell-type model, and a
sanity check on a finished submission file:

  * any cell types. `cells=("hepa",)` scores the bonus specialist model: S4 needs
    a pair, so with fewer than two cell types it is dropped, and the point total
    shrinks with it rather than quietly scoring those points as zero.
  * either `R_hi` convention, or your own dict.
  * log2 arrays, ratio arrays, DataFrames, or two CSV files -- see `score_frame`
    and `score_submission`. Submissions are ratios, the blocks are defined on
    log2, and converting in four places is how the two drift apart.

Nothing here is used in training, only to measure. It imports no model code, so
it can be lifted out of this repository and pointed at anyone's predictions.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

from .data import CELLS, SUBMISSION_COLS

R_LO = 0.1247
LEAFLET_R_HI = {"mtubes": 0.4911, "tcell": 0.6976, "hepa": 0.3858}
LEAFLET_KAPPA = {"mtubes": 0.8518, "tcell": 1.0658, "hepa": 0.6422}
PAIRS = (("mtubes", "tcell"), ("mtubes", "hepa"), ("tcell", "hepa"))

# Points per cell type for blocks 1-3, and the flat total for block 4.
PTS_S1, PTS_S2, PTS_S3, PTS_S4 = 7.0, 6.0, 5.0, 21.0

#: The main task's weights: 21 + 18 + 15 over three cell types, plus 21 for S4.
MAIN_POINTS = (PTS_S1, PTS_S2, PTS_S3)

#: The bonus task's weights, from the task description: "up to 3 extra points
#: each" for one cell type, so 3 + 3 + 3 = 9, and the three blocks weigh the
#: same. Carrying the main task's 7/6/5 over to one column and halving the
#: total is close but not equal -- it overweights S1 and underweights S3, and
#: the weights are not cosmetic: `fit_calibration` picks lambda by maximising
#: the total, so the wrong weights can pick the wrong lambda.
BONUS_POINTS = (3.0, 3.0, 3.0)


def _clip01(x: float) -> float:
    return float(min(max(x, 0.0), 1.0))


@dataclass
class Score:
    s1: float = 0.0
    s2: float = 0.0
    s3: float = 0.0
    s4: float = 0.0
    detail: dict = field(default_factory=dict)
    cells: tuple[str, ...] = CELLS
    #: Points per cell type for blocks 1-3: MAIN_POINTS or BONUS_POINTS.
    points: tuple[float, float, float] = MAIN_POINTS
    #: True when fewer than two cell types were scored, so no pair exists for S4.
    s4_scored: bool = True

    @property
    def total(self) -> float:
        return self.s1 + self.s2 + self.s3 + self.s4

    @property
    def max_s1(self) -> float:
        return self.points[0] * len(self.cells)

    @property
    def max_s2(self) -> float:
        return self.points[1] * len(self.cells)

    @property
    def max_s3(self) -> float:
        return self.points[2] * len(self.cells)

    @property
    def max_s4(self) -> float:
        """S4 is the main task's block only; the bonus is not scored on it."""
        return PTS_S4 if self.s4_scored else 0.0

    @property
    def max_total(self) -> float:
        """The points actually on offer. For the full task this is 75; for a
        single-cell-type model it is 18, and reporting that as `x/75` would
        understate the model by a factor of four."""
        return self.max_s1 + self.max_s2 + self.max_s3 + self.max_s4

    def as_dict(self) -> dict:
        return {"s1": self.s1, "s2": self.s2, "s3": self.s3, "s4": self.s4,
                "total": self.total, "max_total": self.max_total,
                "cells": list(self.cells), "s4_scored": self.s4_scored,
                "points": list(self.points),
                "detail": self.detail}

    def __str__(self) -> str:
        parts = [f"S1 {self.s1:5.2f}/{self.max_s1:<2.0f}",
                 f"S2 {self.s2:5.2f}/{self.max_s2:<2.0f}",
                 f"S3 {self.s3:5.2f}/{self.max_s3:<2.0f}"]
        parts.append(f"S4 {self.s4:5.2f}/{self.max_s4:<2.0f}" if self.s4_scored
                     else "S4    n/a")
        return "  ".join(parts) + f"  = {self.total:5.2f}/{self.max_total:.0f}"


def score(y_true: dict[str, np.ndarray], y_pred: dict[str, np.ndarray],
          r_hi: str | dict[str, float] = "fold",
          cells: tuple[str, ...] | None = None,
          points: tuple[float, float, float] | None = None) -> Score:
    """Score predictions against truth.

    `y_true` / `y_pred` map cell type to log2 activity; NaN marks unmeasured, and
    a row is used by a block only where both sides are finite.

    `cells` restricts scoring to a subset -- `("hepa",)` for the bonus specialist
    model. Block 4 compares pairs of cell types, so with fewer than two it is
    dropped and `max_total` shrinks accordingly.

    `points` chooses the weights for blocks 1-3: `MAIN_POINTS` (7/6/5 per cell
    type) or `BONUS_POINTS` (3/3/3, what the bonus task actually pays). It is
    deliberately explicit rather than inferred from `len(cells)`, because a
    one-cell slice of the main task's score is a legitimate diagnostic and must
    stay on the main task's scale.
    """
    cells = tuple(cells) if cells is not None else CELLS
    unknown = set(cells) - set(CELLS)
    if unknown:
        raise ValueError(f"unknown cell types {sorted(unknown)}; known: {list(CELLS)}")
    if not cells:
        raise ValueError("no cell types to score")
    for side, d in (("y_true", y_true), ("y_pred", y_pred)):
        missing = [c for c in cells if c not in d]
        if missing:
            raise ValueError(f"{side} is missing cell types {missing}")

    points = tuple(points) if points is not None else MAIN_POINTS
    if len(points) != 3:
        raise ValueError(f"points must be three weights, for blocks 1-3; got {points}")
    pts_s1, pts_s2, pts_s3 = points
    out = Score(cells=cells, s4_scored=len(cells) >= 2, points=points)
    for cell in cells:
        yt, yp = np.asarray(y_true[cell], float), np.asarray(y_pred[cell], float)
        m = np.isfinite(yt) & np.isfinite(yp)
        yt, yp = yt[m], yp[m]
        if yt.size == 0:
            continue
        active = yt > 0
        pi = active.mean()

        # Block 1 -- adjusted AUPRC over all benchmark sequences.
        if 0 < pi < 1:
            auprc = average_precision_score(active, yp)
            s1 = pts_s1 * _clip01((auprc - pi) / (1 - pi))
        else:
            auprc, s1 = float("nan"), 0.0
        out.s1 += s1

        # Blocks 2 and 3 -- true actives only.
        if active.sum() >= 3:
            rho = spearmanr(yt[active], yp[active]).statistic
            rho = 0.0 if not np.isfinite(rho) else rho
            s2 = pts_s2 * _clip01(rho)
            rmse = float(np.sqrt(np.mean((yp[active] - yt[active]) ** 2)))
            if r_hi == "leaflet":
                hi = LEAFLET_R_HI[cell]
            elif r_hi == "fold":
                # RMSE of the constant predictor kappa on this fold's actives,
                # kappa itself taken from the leaflet (it does reproduce exactly).
                hi = float(np.sqrt(np.mean((LEAFLET_KAPPA[cell] - yt[active]) ** 2)))
            else:
                hi = float(r_hi[cell])
            s3 = pts_s3 * _clip01((hi - rmse) / (hi - R_LO)) if hi > R_LO else 0.0
        else:
            rho, rmse, hi, s2, s3 = float("nan"), float("nan"), float("nan"), 0.0, 0.0
        out.s2 += s2
        out.s3 += s3
        out.detail[cell] = {"n": int(yt.size), "pi": float(pi), "auprc": float(auprc),
                            "rho_active": float(rho), "rmse": float(rmse), "r_hi": float(hi),
                            "s1": s1, "s2": s2, "s3": s3}

    # Block 4 -- Spearman of predicted vs measured delta-log2, over the pairs.
    # The leaflet averages the pair correlations and clips once, at the end, so a
    # strong pair can carry a negative one; clipping each pair first would not be
    # the same number.
    if not out.s4_scored:
        return out
    rhos = []
    for a, b in PAIRS:
        if a not in cells or b not in cells:
            continue
        ta, tb = np.asarray(y_true[a], float), np.asarray(y_true[b], float)
        pa, pb = np.asarray(y_pred[a], float), np.asarray(y_pred[b], float)
        m = np.isfinite(ta) & np.isfinite(tb) & np.isfinite(pa) & np.isfinite(pb)
        if m.sum() < 3:
            continue
        r = spearmanr(ta[m] - tb[m], pa[m] - pb[m]).statistic
        r = 0.0 if not np.isfinite(r) else float(r)
        rhos.append(r)
        out.detail[f"delta_{a}_{b}"] = {"n": int(m.sum()), "rho": r}
    if rhos:
        out.s4 = PTS_S4 * _clip01(float(np.mean(rhos)))
    return out


def to_log2(ratios: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Submissions carry ratios; every block is defined on their log2. A
    non-positive ratio has no log2 and the scorer rejects it, so it becomes NaN
    here rather than a silent -inf that would poison a mean."""
    out = {}
    for cell, r in ratios.items():
        r = np.asarray(r, float)
        bad = ~(r > 0) | ~np.isfinite(r)
        safe = np.where(bad, np.nan, r)
        with np.errstate(invalid="ignore"):
            out[cell] = np.log2(safe)
    return out


def score_frame(truth: pd.DataFrame, pred: pd.DataFrame, *, on: str = "guid",
                ratios: bool = True, r_hi: str | dict[str, float] = "fold",
                cells: tuple[str, ...] | None = None,
                points: tuple[float, float, float] | None = None) -> Score:
    """Score two DataFrames joined on `guid`, not on row order.

    Row order is the quiet way to score the wrong thing: a submission sorted
    differently from the truth still has the right shape and the right columns,
    and scores like noise. Joining on the identifier makes that impossible.

    `ratios=True` reads `rel_*` columns (submission format); `ratios=False` reads
    `log2_*` columns.
    """
    cells = tuple(cells) if cells is not None else CELLS
    prefix = "rel_" if ratios else "log2_"
    cols = [f"{prefix}{c}" for c in cells]

    for name, frame, needed in (("truth", truth, [on, *cols]), ("pred", pred, [on, *cols])):
        absent = [c for c in needed if c not in frame.columns]
        if absent:
            raise ValueError(f"{name} frame is missing columns {absent}")
        if frame[on].duplicated().any():
            dupes = frame.loc[frame[on].duplicated(), on].unique()[:5]
            raise ValueError(f"{name} frame has duplicate {on} values, e.g. {list(dupes)}")

    merged = truth[[on, *cols]].merge(pred[[on, *cols]], on=on, how="inner",
                                      suffixes=("_true", "_pred"))
    if merged.empty:
        raise ValueError(f"no rows in common on {on!r}: nothing to score")
    only_truth = len(truth) - len(merged)
    only_pred = len(pred) - len(merged)

    yt = {c: merged[f"{prefix}{c}_true"].to_numpy(float) for c in cells}
    yp = {c: merged[f"{prefix}{c}_pred"].to_numpy(float) for c in cells}
    if ratios:
        yt, yp = to_log2(yt), to_log2(yp)

    out = score(yt, yp, r_hi=r_hi, cells=cells, points=points)
    out.detail["join"] = {"matched": len(merged), "truth_only": only_truth,
                          "pred_only": only_pred}
    return out


def score_submission(submission: str | Path, truth: str | Path, **kwargs) -> Score:
    """Score a submission CSV against a labelled CSV or the training TSV.

    The point of the file-level entry: the thing we hand in is a file, so the
    last check before handing it in should read that same file rather than an
    array that is one transformation removed from it.
    """
    sub = pd.read_csv(submission)
    truth_path = Path(truth)
    sep = "\t" if truth_path.suffix.lower() in (".tsv", ".tab", ".txt") else ","
    tru = pd.read_csv(truth_path, sep=sep, encoding="utf-8-sig")

    if list(sub.columns) != list(SUBMISSION_COLS):
        raise ValueError(f"submission columns are {list(sub.columns)}, "
                         f"expected {list(SUBMISSION_COLS)}")
    return score_frame(tru, sub, **kwargs)


def constant_baseline(y_true: dict[str, np.ndarray],
                      cells: tuple[str, ...] | None = None) -> dict[str, np.ndarray]:
    """Predict kappa_c everywhere. This is the floor the leaflet defines:
    a submission that does not beat it scores zero on S3 (and zero on S4, since
    every predicted delta is then a constant)."""
    cells = tuple(cells) if cells is not None else CELLS
    n = len(next(iter(y_true.values())))
    return {c: np.full(n, LEAFLET_KAPPA[c]) for c in cells}
